"""The menus of the Drawing sheets window for working on the sheets: copies, names and order of sheets, dimensions, marks,
turning, arranging, drawing on the paper, guides, hatches. They are in its More menu and in the right-click menus of the
list of sheets, the list of views and the sheet itself.

A part of ui/sheets_window.py's window, with ui/sheet_canvas.py (tools) and ui/sheet_picking.py (choosing, moving).
"""
from __future__ import annotations

import math

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from ..sheets import arrange, details, handdims, hatchrules, marks, shapes

PLANS = ("plan", "site")
TURNS = (*PLANS, "section", "elevation", "detail")


class SheetMenus:
    """Mixed into SheetsWindow."""

    # ---- putting it together -----------------------------------------------------------------------------------------
    def _mn_wire(self) -> None:
        """Once, at the end of the window's _build, when everything is switched on."""
        self.preview.setMouseTracking(True)
        self.preview.setFocusPolicy(Qt.ClickFocus)
        sl, vl = self.sheet_list, self.view_list
        sl.setEditTriggers(QtWidgets.QAbstractItemView.DoubleClicked | QtWidgets.QAbstractItemView.EditKeyPressed)
        sl.setDragDropMode(QtWidgets.QAbstractItemView.InternalMove)
        sl.setToolTip("Double click to rename, drag to change the order, right click for more")
        sl.itemChanged.connect(self._mn_renamed)
        sl.model().rowsMoved.connect(lambda *_: QtCore.QTimer.singleShot(0, self._mn_dragged))
        sl.setContextMenuPolicy(Qt.CustomContextMenu)
        sl.customContextMenuRequested.connect(self._mn_sheet_menu)
        vl.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        vl.setToolTip("Choose several with Shift or Ctrl, right click for more")
        vl.itemSelectionChanged.connect(self._cv_list_picked)
        vl.setContextMenuPolicy(Qt.CustomContextMenu)
        vl.customContextMenuRequested.connect(self._mn_view_menu)
        for keys, fn in ((QtGui.QKeySequence.Undo, "undo"), (QtGui.QKeySequence.Redo, "redo")):
            QtGui.QShortcut(keys, self, activated=lambda f=fn: self._mn_undo(f))
        m = self.more_menu
        first = m.actions()[0] if m.actions() else None
        self._mn_subs = {}
        for title, fill in (("Sheet", self._fill_sheet), ("Dimension", self._fill_dims), ("Marks on a plan", self._fill_marks),
                            ("Detail", self._fill_detail), ("Draw on the paper", self._fill_draw),
                            ("Arrange", self._fill_arrange), ("Guides and grid", self._fill_guides)):
            sub = QtWidgets.QMenu(title, m)
            sub.aboutToShow.connect(lambda s=sub, f=fill: (s.clear(), f(s)))
            fill(sub)  # so it is never an empty menu
            m.insertMenu(first, sub)
            self._mn_subs[title] = sub
        act = QtGui.QAction("Hatches by material, tag or group…", m)
        act.triggered.connect(lambda *_: self.edit_hatches())
        m.insertAction(first, act)
        m.insertSeparator(first)

    @staticmethod
    def _act(menu, text: str, fn, on: bool = True, checked=None):
        a = menu.addAction(text)
        a.setEnabled(bool(on))
        if checked is not None:
            a.setCheckable(True)
            a.setChecked(bool(checked))
        a.triggered.connect(lambda *_a: fn())
        return a

    def _mn_undo(self, what: str) -> None:
        """Undo and Redo of the main window, with the sheets shown as they are then."""
        self.flush_spin()
        self.stop_tool()
        getattr(self.win, what)()
        self.reload_if_changed()

    def _mn_items(self) -> None:
        """The names in the list of sheets can be typed over."""
        for i in range(self.sheet_list.count()):
            it = self.sheet_list.item(i)
            it.setFlags((it.flags() | Qt.ItemIsEditable) & ~Qt.ItemIsDropEnabled)
            it.setData(Qt.UserRole, i)

    # ---- sheets ------------------------------------------------------------------------------------------------------
    def _fill_sheet(self, m) -> None:
        i, n = self.sheet_list.currentRow(), len(self._sheets)
        self._act(m, "Duplicate", self.duplicate_sheet, i >= 0)
        self._act(m, "Rename…", self.ask_sheet_name, i >= 0)
        self._act(m, "Move up", lambda: self.move_sheet(-1), i > 0)
        self._act(m, "Move down", lambda: self.move_sheet(1), 0 <= i < n - 1)
        self._act(m, "Number the sheets 1, 2, 3 …", self.number_sheets, n > 0)

    def _mn_sheet_menu(self, pos) -> None:
        it = self.sheet_list.itemAt(pos)
        if it is not None:
            self.sheet_list.setCurrentItem(it)
        m = QtWidgets.QMenu(self)
        self._fill_sheet(m)
        m.addSeparator()
        self._act(m, "Remove", self.remove_sheet, self._cur_sheet() is not None)
        m.popup(self.sheet_list.viewport().mapToGlobal(pos))

    def duplicate_sheet(self):
        """A copy of the current sheet right after it: one undo step."""
        i = self.sheet_list.currentRow()
        if self._cur_sheet() is None:
            return None
        self.flush_spin()
        new = arrange.duplicate(self._sheets, i)
        self._sheets.insert(i + 1, new)
        self._commit()
        self._fill_sheets(i + 1)
        return new

    def rename_sheet(self, name: str) -> bool:
        sh, name = self._cur_sheet(), " ".join(str(name).split())
        if sh is None or not name or sh.name == name:
            return False
        sh.name = name[:120]
        self._commit()
        self._fill_sheets(self.sheet_list.currentRow(), self.view_list.currentRow())
        return True

    def ask_sheet_name(self) -> bool:
        sh = self._cur_sheet()
        if sh is None:
            return False
        text, ok = QtWidgets.QInputDialog.getText(self, "Rename the sheet", "Its name:", text=sh.name)
        return bool(ok) and self.rename_sheet(text)

    def _mn_renamed(self, item) -> None:
        i = self.sheet_list.row(item)
        if self._busy or not 0 <= i < len(self._sheets):
            return
        name = " ".join(item.text().split())
        if name and name != self._sheets[i].name:
            self._sheets[i].name = name[:120]
            self._commit()
        busy, self._busy = self._busy, True
        try:
            if i < len(self._sheets):
                item.setText(self._sheets[i].name)
        finally:
            self._busy = busy

    def move_sheet(self, by: int) -> bool:
        i = self.sheet_list.currentRow()
        j = i + by
        if self._cur_sheet() is None or not 0 <= j < len(self._sheets):
            return False
        self.flush_spin()
        self._sheets.insert(j, self._sheets.pop(i))
        self._commit()
        self._fill_sheets(j)
        return True

    def _mn_dragged(self) -> None:
        """The list was put in another order by a drag: the sheets follow it."""
        order = [self.sheet_list.item(i).data(Qt.UserRole) for i in range(self.sheet_list.count())]
        if sorted(order) != list(range(len(self._sheets))):
            self._fill_sheets(0)
            return
        at = self.sheet_list.currentRow()
        if order != sorted(order):
            self.flush_spin()
            self._sheets = [self._sheets[i] for i in order]
            self._commit()
            self._fill_sheets(at)

    def number_sheets(self) -> None:
        arrange.renumber(self._sheets)
        self._commit()
        self._show_sheet(self.view_list.currentRow())

    # ---- the menus of what is on the sheet ---------------------------------------------------------------------------
    def _mn_view_menu(self, pos) -> None:
        refs = self.picked()
        m = QtWidgets.QMenu(self)
        if refs:
            self.fill_thing_menu(m, refs)
        else:
            self.fill_paper_menu(m)
        m.popup(self.view_list.viewport().mapToGlobal(pos))

    def show_canvas_menu(self, pos, where) -> None:
        """The right-click menu of the sheet: of what is under the mouse, or of the paper."""
        sd = self._cv_now()
        if sd is None:
            return
        x, y = self._cv_paper(pos)
        ref = arrange.at_point(self._cur_sheet(), sd, x, y, 5.0 / self._cv_frame()[0])
        if ref is None:
            self.pick([])
        elif ref not in self._picked:
            self.pick([ref])
        m = QtWidgets.QMenu(self)
        if ref is None:
            self.fill_paper_menu(m)
        else:
            self.fill_thing_menu(m, self.picked(), (x, y))
        m.popup(where)

    def fill_paper_menu(self, m) -> None:
        self._fill_dims(m.addMenu("Dimension"))
        self._fill_draw(m.addMenu("Draw on the paper"))
        self._fill_detail(m.addMenu("Detail"))
        self._fill_guides(m.addMenu("Guides and grid"))
        if self._zoom > 1:
            self._act(m, "Show the whole sheet", lambda: self.zoom_sheet(1e-6))

    def fill_thing_menu(self, m, refs, at=None) -> None:
        """What can be done with these things of the sheet."""
        sh, one = self._cur_sheet(), refs[0] if len(refs) == 1 else None
        views = [sh.views[r[1]] for r in refs if r[0] == "view"]
        if one and one[0] == "view":
            v = views[0]
            self._act(m, "Options…", self.edit_view_options)
            self._act(m, "Place by a click", lambda: self._wait_for_click("place"))
            if v.kind in handdims.VIEWS:
                self._fill_dims(m.addMenu("Dimension"))
                if v.kind != "detail":
                    self._fill_detail(m.addMenu("Detail"))
            if v.kind in PLANS:
                self._fill_marks(m.addMenu("Marks on a plan"))
        elif one and one[0] == "dim":
            dim = arrange.thing(sh, one)
            self._act(m, "Change the words…", lambda: self.edit_thing(one, at))
            if dim.get("kind") != "angle":
                w = m.addMenu("Measure")
                for text, deg in (("From end to end", None), ("Level", 0.0), ("Upright", 90.0)):
                    self._act(w, text, lambda d=deg: self.measure_along(one, d), checked=self._mn_way(one) == deg)
        elif one and one[0] == "guide":
            self._act(m, "Place…", lambda: self.edit_thing(one, at))
        if one and one[0] == "shape" and arrange.thing(sh, one).get("t") == "text":
            self._act(m, "Change the words…", lambda: self.edit_thing(one, at))
        if refs and all(r[0] == "shape" for r in refs):
            self._act(m, "Look…", lambda: self.edit_look(refs))
            self._act(m, "To the front", lambda: self.order_shapes(refs, True))
            self._act(m, "To the back", lambda: self.order_shapes(refs, False))
        if any(v.kind in TURNS for v in views):
            t = m.addMenu("Turn")
            self._act(t, "Turn by…", self.ask_turn)
            if any(v.kind in PLANS for v in views):
                self._act(t, "North up", lambda: self.turn_views(None))
            self._act(t, "Not turned", lambda: self.turn_views(0.0))
        if any(r[0] in ("view", "shape") for r in refs):
            self._fill_arrange(m.addMenu("Arrange"))
        if views and len(self._sheets) > 1:
            to = m.addMenu("Move to sheet")
            for i, s in enumerate(self._sheets):
                if s is not sh:
                    self._act(to, s.name, lambda j=i: self.move_to_sheet(j))
        m.addSeparator()
        self._act(m, "Delete", self._mn_delete)

    def _mn_delete(self) -> None:
        self._picked = self.picked()
        self.delete_picked()

    def _fill_dims(self, m) -> None:
        on = self._cur_sheet() is not None
        for name, text in (("dim-line", "One size"), ("dim-chain", "A chain of sizes"),
                           ("dim-base", "Sizes from one point"), ("dim-angle", "An angle")):
            self._act(m, text, lambda n=name: self.start_tool(n), on)

    def _fill_draw(self, m) -> None:
        on = self._cur_sheet() is not None
        for name, text in (("line", "Line"), ("polyline", "Line of many parts"), ("rect", "Rectangle"),
                           ("circle", "Circle"), ("arrow", "Arrow"), ("text", "Text with an arrow"), ("textbox", "Text")):
            self._act(m, text, lambda n=name: self.start_tool(n), on)
        self._act(m, "Picture…", self.add_picture, on)
        m.addSeparator()
        self._act(m, "Look of new lines…", self.edit_style)

    def _fill_detail(self, m) -> None:
        on = self._cur_sheet() is not None
        self._act(m, "A circle to show bigger", lambda: self.start_tool("detail-circle"), on)
        self._act(m, "A box to show bigger", lambda: self.start_tool("detail-box"), on)

    def _mn_plans(self) -> list:
        """The chosen plans, else all plans of the sheet."""
        sh = self._cur_sheet()
        if sh is None:
            return []
        got = [sh.views[r[1]] for r in self.picked() if r[0] == "view"]
        return [v for v in got if v.kind in PLANS] or [v for v in sh.views if v.kind in PLANS]

    def _fill_marks(self, m) -> None:
        plans = self._mn_plans()
        on = bool(plans) and all(v.options.get("sections") for v in plans)
        self._act(m, "Show where the sections are cut", lambda: self.show_section_marks(not on), plans, checked=on)
        self._act(m, "Coordinate grid…", self.edit_coordinate_grid, plans)

    def _fill_arrange(self, m) -> None:
        sh = self._cur_sheet()
        refs = [r for r in self.picked() if r[0] in ("view", "shape")] if sh is not None else []
        for how, text in arrange.ALIGN.items():
            self._act(m, f"Line up: {text.lower()}", lambda h=how: self.align_picked(h), len(refs) > 1)
        m.addSeparator()
        self._act(m, "Same gaps across", lambda: self.align_picked("x"), len(refs) > 2)
        self._act(m, "Same gaps up and down", lambda: self.align_picked("y"), len(refs) > 2)
        m.addSeparator()
        self._act(m, "Group", lambda: self.group_picked(True), len(refs) > 1)
        self._act(m, "Ungroup", lambda: self.group_picked(False), any(arrange.grouped(sh, r) for r in refs))
        fixed = [arrange.locked(sh, r) for r in refs]
        self._act(m, "Lock", lambda: self.lock_picked(True), refs and not all(fixed))
        self._act(m, "Unlock", lambda: self.lock_picked(False), any(fixed))

    def _fill_guides(self, m) -> None:
        sh = self._cur_sheet()
        self._act(m, "Upright guide", lambda: self.start_tool("guide-x"), sh is not None)
        self._act(m, "Level guide", lambda: self.start_tool("guide-y"), sh is not None)
        self._act(m, "Delete all guides", self.clear_guides, sh is not None and arrange.guides(sh))
        self._act(m, "Grid on the paper…", self.edit_paper_grid, sh is not None)

    # ---- what they do ------------------------------------------------------------------------------------------------
    def edit_thing(self, ref, at=None):
        """A double click: the words of a dimension or a text, the look of a line, the options of a view."""
        sh = self._cur_sheet()
        t = arrange.thing(sh, ref)
        if t is None:
            return False
        if ref[0] == "view":
            self.pick([ref])
            return self.edit_view_options()
        if ref[0] == "guide":
            v, ok = QtWidgets.QInputDialog.getDouble(
                self, "Guide", "From the left (mm):" if t[0] == "x" else "From the bottom (mm):", t[1], 0, 5000, 2)
            if ok:
                self._cv_move_guide(ref[1], v)
            return ok
        if ref[0] == "dim":
            return self._mn_dim_words(ref, at)
        if t.get("t") != "text":
            return self.edit_look([ref])
        text = self._ask_words("Text on the sheet", str(t.get("text") or ""))
        return bool(text) and self._mn_change([ref], {"text": text})

    def _mn_dim_words(self, ref, at) -> bool:
        """Own words in place of the number of the size nearest to *at*; empty: the number again."""
        sd = self._cv_now()
        boxes = [(what[3], d.bbox()) for what, d in sd.drawn if what[:3] == tuple(ref)]
        j = 0
        if at is not None and boxes:
            j = min(boxes, key=lambda b: math.dist(at, ((b[1][0] + b[1][2]) / 2, (b[1][1] + b[1][3]) / 2)))[0]
        dim = dict(arrange.thing(self._cur_sheet(), ref))
        texts = dict(dim["texts"]) if isinstance(dim.get("texts"), dict) else {}
        text, ok = QtWidgets.QInputDialog.getText(
            self, "Words of the size", "The words in place of the number. <> is the number itself, so “<> clear” gives "
                                       "“4.00 clear”.\nLeave only <> to have the number again.",
            text=str(texts.get(str(j), "<>")))
        return bool(ok) and self.set_dim_text(ref, j, text)

    def set_dim_text(self, ref, size: int, text: str) -> bool:
        dim = dict(arrange.thing(self._cur_sheet(), ref))
        texts = dict(dim["texts"]) if isinstance(dim.get("texts"), dict) else {}
        texts.pop(str(size), None)
        if text.strip() not in ("", "<>"):
            texts[str(size)] = text.strip()
        dim["texts"] = texts
        if not texts:
            del dim["texts"]
        return self.set_dim(ref, dim)

    def _mn_way(self, ref):
        """How a dimension measures on the paper: None (end to end), 0 (level) or 90 (upright); else its angle."""
        d = arrange.thing(self._cur_sheet(), ref)
        if not shapes.finite(d.get("dir")):
            return None
        return round((float(d["dir"]) + handdims.turn_of(self._cur_sheet().views[ref[1]])) % 180.0, 3)

    def measure_along(self, ref, deg) -> bool:
        """Measure from end to end (None), level (0) or upright (90) on the paper; the line stays where it is."""
        sh, sd = self._cur_sheet(), self._cv_now()
        v, dim = sh.views[ref[1]], dict(arrange.thing(sh, ref))
        P, _ok = handdims.points(self.prj, dim, sd.results[ref[1]].ctx)
        turn = handdims.turn_of(v)
        u = handdims.along(dim, P, turn) if len(P) > 1 else None
        new = {**dim, "dir": None if deg is None else round(deg - turn, 4)}
        w = handdims.along(new, P, turn) if u is not None else None
        if w is None or np.ptp((P - P[0]) @ w) < handdims.MIN_SPAN:
            self._warn(["Its points have no size that way."])
            return False
        mid = P.mean(0) + np.array([-u[1], u[0]]) * (float(dim["off"]) - float((P.mean(0) - P[0]) @ [-u[1], u[0]]))
        new["off"] = round(handdims.offset_at(P, w, mid), 3)
        if abs(new["off"]) < 5.0:
            new["off"] = 10.0
        return self.set_dim(ref, new)

    def _mn_change(self, refs, values: dict) -> bool:
        """Put values into drawn things."""
        sh = self._cur_sheet()
        ds = shapes.of(sh)
        for r in refs:
            ds[r[1]] = {**ds[r[1]], **values}
        sh.extra[shapes.KEY] = ds
        return self._cv_commit()

    def edit_look(self, refs) -> bool:
        from .sheet_more_dialogs import LookDialog

        s = arrange.thing(self._cur_sheet(), refs[0])
        d = LookDialog(s if len(refs) == 1 else {k: v for k, v in s.items() if k in shapes.STYLE}, self)
        return d.exec() == QtWidgets.QDialog.Accepted and self._mn_change(refs, d.values())

    def edit_style(self) -> bool:
        """The look of what is drawn from now on."""
        from .sheet_more_dialogs import LookDialog

        d = LookDialog(self._style, self)
        if d.exec() != QtWidgets.QDialog.Accepted:
            return False
        self._style = {k: v for k, v in d.values().items() if k in shapes.STYLE}
        return True

    def order_shapes(self, refs, front: bool) -> bool:
        sh, n = self._cur_sheet(), {r[1] for r in refs if r[0] == "shape"}
        ds = shapes.of(sh)
        mine, rest = [s for i, s in enumerate(ds) if i in n], [s for i, s in enumerate(ds) if i not in n]
        sh.extra[shapes.KEY] = [*rest, *mine] if front else [*mine, *rest]
        done = self._cv_commit()
        at = len(rest) if front else 0
        self.pick([("shape", at + i) for i in range(len(mine))])
        return done

    def ask_turn(self) -> bool:
        sh = self._cur_sheet()
        now = next((details.turn(sh.views[r[1]]) for r in self.picked() if r[0] == "view"), 0.0)
        v, ok = QtWidgets.QInputDialog.getDouble(self, "Turn the view", "Degrees, against the clock (a minus turns it "
                                                 "with the clock):", now - 360 if now > 180 else now, -360, 360, 2)
        return ok and self.turn_views(v)

    def turn_views(self, deg) -> bool:
        """Turn the chosen views to *deg* degrees; None: plans with north at the top."""
        sh, hit = self._cur_sheet(), False
        for r in self.picked():
            v = sh.views[r[1]] if r[0] == "view" else None
            if v is None or v.kind not in (PLANS if deg is None else TURNS):
                continue
            hit = True
            t = (details.north_up(self.prj) if deg is None else float(deg)) % 360.0
            if min(t, 360 - t) < 1e-6:
                v.options.pop("turn", None)
            else:
                v.options["turn"] = round(t, 4)
        if not hit:
            return False
        picked = list(self._picked)
        changed = self._commit()
        if not changed:
            self._warn(["It is turned like that already."])
        self._picked = picked
        return changed

    def show_section_marks(self, on: bool) -> bool:
        plans = self._mn_plans()
        for v in plans:
            v.options.pop("sections", None)
            if on:
                v.options["sections"] = True
        done = self._commit()
        if on and plans and not marks.sections(self._sheets):
            self._warn(["There is no section on the sheets yet. Its mark comes as soon as you add one (Add view, "
                        "Section)."])
        return done

    def edit_coordinate_grid(self) -> bool:
        from .sheet_more_dialogs import CoordinateGridDialog

        plans = self._mn_plans()
        if not plans:
            return False
        names = marks.world_frame(self.prj)[2]
        real = "It shows real-world coordinates (east and north)." if names[0] == "E" else \
            "It shows the design's own x and y. Set the project's Location to have real-world coordinates."
        d = CoordinateGridDialog(plans[0].options.get("grid"), real, self)
        return d.exec() == QtWidgets.QDialog.Accepted and self.set_coordinate_grid(d.value())

    def set_coordinate_grid(self, value) -> bool:
        for v in self._mn_plans():
            v.options.pop("grid", None)
            if value:
                v.options["grid"] = dict(value)
        return self._commit()

    def move_to_sheet(self, index: int) -> int:
        """The chosen views go to another sheet (with what is drawn on them); how many went."""
        sh = self._cur_sheet()
        rows = sorted({r[1] for r in self.picked() if r[0] == "view"})
        if not rows or not 0 <= index < len(self._sheets) or self._sheets[index] is sh:
            return 0
        to = self._sheets[index]
        for i in rows:
            v = sh.views[i]
            v.x = v.y = None
            v.extra.pop("group", None)
            v.extra.pop("locked", None)
            to.views.append(v)
        sh.views[:] = [v for i, v in enumerate(sh.views) if i not in rows]
        self._commit()
        self._fill_sheets(index, len(to.views) - 1)
        self._warn([f"Moved to “{to.name}”."])
        return len(rows)

    def align_picked(self, how: str) -> int:
        """Line up (a name of arrange.ALIGN) or the same gaps ("x", "y")."""
        sh, sd, refs = self._cur_sheet(), self._cv_now(), self.picked()
        if sd is None:
            return 0
        n = arrange.distribute(sh, sd, refs, how) if how in ("x", "y") else arrange.align(sh, sd, refs, how)
        if n:
            self._cv_commit()
        else:
            self._warn(["They are in line already." if len(refs) > 1 else "Choose several things first: click with Shift."])
        return n

    def group_picked(self, on: bool) -> bool:
        refs = self.picked()
        done = (arrange.group if on else arrange.ungroup)(self._cur_sheet(), refs)
        if done:
            self._cv_commit()
            self.pick(refs)
        return done

    def lock_picked(self, on: bool) -> None:
        sd, sh = self._cv_now(), self._cur_sheet()
        refs = self.picked()
        if on and sd is not None and any(r[0] == "view" for r in refs):
            arrange.pin(sh, sd)  # a locked view must not be shifted by the others either
        arrange.set_locked(sh, refs, on)
        self._cv_commit()
        self._cv_over()

    def clear_guides(self) -> None:
        arrange.set_guides(self._cur_sheet(), [])
        self._cv_commit()

    def edit_paper_grid(self) -> bool:
        from .sheet_more_dialogs import PaperGridDialog

        d = PaperGridDialog(*arrange.grid_of(self._cur_sheet()), self)
        if d.exec() != QtWidgets.QDialog.Accepted:
            return False
        arrange.set_grid(self._cur_sheet(), *d.value())
        return self._cv_commit()

    # ---- hatches -----------------------------------------------------------------------------------------------------
    def edit_hatches(self) -> bool:
        from .sheet_more_dialogs import HatchRulesDialog

        d = HatchRulesDialog(hatchrules.of_project(self._sheets), hatchrules.targets(self.prj), self)
        return d.exec() == QtWidgets.QDialog.Accepted and self.set_hatches(d.value())

    def set_hatches(self, hs) -> bool:
        """The same hatches on every sheet of the project."""
        if not self._sheets:
            self._warn(["Add a sheet first."])
            return False
        hatchrules.put(self._sheets, hs)
        return self._commit()

    def _mn_view_hatches(self, new: dict | None) -> None:
        """After a view's options changed: take in patterns read there, let go of those nothing uses."""
        hs = hatchrules.of_project(self._sheets)
        if new or hs.patterns:
            hs.patterns.update(new or {})
            hatchrules.put(self._sheets, hs)

    def _mn_same_hatches(self, old) -> None:
        """Sheets that came from a set-up have the project's hatches too. *old*: the sheets there were."""
        hs = hatchrules.of_project([*old, *self._sheets])
        if hs.rules or hs.patterns:
            hatchrules.put(self._sheets, hs)
