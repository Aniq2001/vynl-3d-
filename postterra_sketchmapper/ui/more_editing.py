"""More editing for the main window: Cut, Paste in Place, Repeat, Swap component, Reset scale, Select touching / same
shape / invert, the Ellipse, Smooth Closed Curve, one-corner Round and Cut off, Divide an Edge, and looking straight at
a face. The geometry is in ../more_editing.py.

A mixin, first in MainWindow's bases (it hands on with super() in every method it takes over, as ui/su_keys.py does).
One entry point, ``_install_more_editing()``, called at the end of ``__init__``: it adds the menu entries and returns
the typed commands, ``[(name, "aliases", help, title)]`` and ``{name: function(rest of the line)}``. ``run_command``
here already runs them, with what is typed after the name (``ELLIPSE 6,4``).

The tools are click modes of their own. The hooks taken over: ``_cad_click`` (a click), ``_su_draw_move`` (the mouse
moved), ``_su_draw_typed`` (a typed value), ``_ext_finish`` (Enter), ``_su_tools_mode_changed`` and ``_tool_busy``
(Esc and changing tools).
"""
from __future__ import annotations

import math

import numpy as np
from PySide6 import QtGui, QtWidgets
from PySide6.QtCore import Qt

from .. import cad
from .. import more_editing as me
from .. import opening_fit
from .su_keys import has_length_unit, parse_segments

# mode: (label, hint, what it does, steps, keys, icon)
MODES = {
    "ellipse": (
        "Ellipse", "Ellipse: click the centre, then the end of the first radius, then how wide · or type 6,4 · 48s: 48 "
                   "sides · Esc cancels",
        "Draw an oval building from its centre.",
        ["Click the centre.", "Click the end of the first radius, or type it.",
         "Click how wide it is, or type the second radius."],
        ["6,4: both radii at once", "48s: 48 sides", "Esc: cancel"], "circle"),
    "closedcurve": (
        "Smooth Closed Curve", "Smooth Closed Curve: click points · Enter or the first point closes it · u takes back "
                               "the last point · Esc cancels",
        "Draw a building with a smooth, rounded outline through the points you click.",
        ["Click points along the outline (3 or more).", "Press Enter, or click the first point, to close it."],
        ["u: take back the last point", "12s: 12 pieces between two points", "Esc: cancel"], "curve"),
    "onefillet": (
        "Round One Corner", "Round One Corner: click a building near the corner, then type the radius · type the "
                            "radius first to round each corner you click",
        "Round just one corner of a building.",
        ["Click a building near the corner.", "Type the radius and press Enter."],
        ["Type the radius first: every corner you click is rounded at once", "Enter: the last radius again",
         "Esc: cancel"], "su-arc"),
    "onechamfer": (
        "Cut Off One Corner", "Cut Off One Corner: click a building near the corner, then type how much to cut along "
                              "the walls · type it first to cut each corner you click",
        "Cut off just one corner of a building with a straight line.",
        ["Click a building near the corner.", "Type how far along the walls to cut and press Enter."],
        ["Type the cut first: every corner you click is cut at once", "Enter: the last cut again", "Esc: cancel"],
        "scissors"),
    "divideedge": (
        "Divide an Edge", "Divide an Edge: click an edge of a building, then type 4 (parts) or 2.5m (longest part)",
        "Put guide points along an edge at equal parts.",
        ["Click an edge of a building.", "Type how many parts, or the longest a part may be (with its unit)."],
        ["4: four equal parts", "2.5m: equal parts of 2.5 m or less", "Edit > Delete Guides takes them away",
         "Esc: cancel"], "ruler-measure"),
    "faceview": (
        "Look Straight at a Face", "Look Straight at a Face: click a wall, a roof or a floor · Esc cancels",
        "Turn the view so you look straight at a face.", ["Click a wall, a roof or a floor."], ["Esc: cancel"],
        "eye"),
}
CORNER_STYLE = {"onefillet": "round", "onechamfer": "bevel"}
NOT_REPEATED = {"select", "present", "orbit", "pan", "zoom", "look", "walk"}  # moving the view is not a command
COMMANDS = (
    ("clipcut", "cutclip", "Cut the selection to the clipboard (Ctrl+X); Ctrl+V puts it back.", "Cut to clipboard"),
    ("inplace", "pasteinplace", "Paste what you copied or cut exactly where it was.", "Paste in Place"),
    ("repeat", "again", "Run the last tool or command again.", "Repeat"),
    ("swap", "swapcomponent", "Put another component where the selected copies are: SWAP and its name (SWAP ALL and "
                              "its name: every copy in the model).", "Swap component"),
    ("touching", "connected selconnected", "Select everything that touches the selection, and all that touches that.",
     "Select touching"),
    ("invert", "invertselection", "Select everything that isn't selected, and nothing that is.", "Invert selection"),
    ("sameshape", "selectshape", "Select everything with the shape and size of the selection.", "Select same shape"),
    ("ellipse", "el oval", "Draw an oval building: click the centre and two radii, or type them: ELLIPSE 6,4 (and a "
                           "turn in degrees: 6,4,30).", "Ellipse"),
    ("closedcurve", "smoothcurve spline", "Draw a building with a smooth outline through the points you click; Enter "
                                          "closes it.", "Smooth Closed Curve"),
    ("fillet", "roundone", "Round one corner of a building: click near it, then type the radius (or FILLET 0.5, then "
                           "click the corners).", "Round One Corner"),
    ("chamfer", "cutcorner", "Cut off one corner of a building: click near it, then type the cut (or CHAMFER 0.5, "
                             "then click the corners).", "Cut Off One Corner"),
    ("divide", "div", "Guide points at equal parts of an edge: click it, then type 4 (parts) or 2.5m (the longest "
                      "part).", "Divide an Edge"),
    ("resetscale", "unscale", "Put the selected groups and components back at their own size.", "Reset Scale"),
    ("ownscale", "scaledefinition scaledef", "Make the size the selected component has now its own size.",
     "Make This Its Own Size"),
    ("faceview", "lookat alignface", "Look straight at a face you click, or at the nearest wall of the selected "
                                     "building.", "Look Straight at a Face"),
)


class SwapDialog(QtWidgets.QDialog):
    """Swap with another component: which one, and whether every copy changes."""

    def __init__(self, parent, names, copies: int, total: int):
        super().__init__(parent)
        self.setWindowTitle("Swap component")
        v = QtWidgets.QVBoxLayout(self)
        what = "this copy" if copies == 1 else f"these {copies} copies"
        v.addWidget(QtWidgets.QLabel(f"Put which component in place of {what}?"))
        self.list = QtWidgets.QListWidget()
        self.list.addItems(list(names))
        self.list.setCurrentRow(0)
        self.list.itemDoubleClicked.connect(lambda *_: self.accept())
        v.addWidget(self.list, 1)
        self.every = QtWidgets.QCheckBox(f"Change every copy in the model ({total})")
        self.every.setEnabled(total > copies)
        v.addWidget(self.every)
        note = QtWidgets.QLabel("The new ones keep the place, turn and scale of the old ones.")
        note.setWordWrap(True)
        v.addWidget(note)
        buttons = QtWidgets.QDialogButtonBox()
        buttons.addButton("Swap", QtWidgets.QDialogButtonBox.AcceptRole)
        buttons.addButton("Cancel", QtWidgets.QDialogButtonBox.RejectRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        v.addWidget(buttons)
        self.resize(360, 380)

    def choice(self) -> tuple:
        it = self.list.currentItem()
        return (None if it is None else it.text()), self.every.isChecked()


class MoreEditing:
    """Mixed into MainWindow (see the module notes)."""

    # ------------------------------------------------------------------ set-up
    def _install_more_editing(self) -> tuple:
        from .. import gui as _gui
        from . import tray as _tray

        self._me_state = None  # the tool's clicks so far
        self._me_size = {}  # mode -> a size typed before the click: used at every click
        self._me_last_size = {}  # mode -> the last size used (Enter takes it again)
        self._me_last = None  # what Repeat runs: ("tool", mode, name) or ("command", text, name)
        self._me_curve_steps = me.CURVE_STEPS
        self.tool_labels = dict(getattr(self, "tool_labels", {}), **{m: row[0] for m, row in MODES.items()})
        group = self.tool_actions["select"].actionGroup()
        for mode, (label, hint, what, steps, keys, icon) in MODES.items():
            _gui.STEP_HINTS[mode] = hint
            _tray.INSTRUCTOR.setdefault(mode, (what, steps, keys))
            act = QtGui.QAction(label, self, checkable=True, toolTip=f"{label} · {hint}")
            act.setProperty("tablerIcon", icon)
            act.triggered.connect(lambda _=False, m=mode: self._tool_chosen(m))
            if group is not None:
                group.addAction(act)
            self.tool_actions[mode] = act

        def action(text, fn, tip, key=None):
            a = QtGui.QAction(text, self, toolTip=tip)
            a.triggered.connect(lambda *_: fn())
            if key is not None:
                a.setShortcut(QtGui.QKeySequence(key))
                self.addAction(a)
            return a

        self.me_cut_act = action("Cut", self.cut_selection, "Take the selection away and keep it for Paste (Ctrl+X)",
                                 "Ctrl+X")
        self.me_inplace_act = action("Paste in Place", self.paste_in_place,
                                     "Paste exactly where it was copied or cut (Ctrl+Alt+V)", "Ctrl+Alt+V")
        self.me_repeat_act = action("Repeat", self.repeat_last, "Run the last tool or command again")
        self.me_repeat_act.setEnabled(False)
        self.me_invert_act = action("Invert selection", self.select_inverted,
                                    "Select everything shown that isn't selected, and nothing that is")
        self.me_touching_act = action("Everything touching", self.select_touching,
                                      "Everything that touches the selection, and all that touches that")
        self.me_shape_act = action("Same shape", self.select_same_shape,
                                   "Everything with the shape and size of the selection, however it is turned")
        self.me_swap_act = action("Swap with Another Component…", self.swap_component_dialog,
                                  "Put another component where the selected copies are")
        self.me_reset_act = action("Reset Scale", self.reset_scale_selected,
                                   "Put the selected groups and components back at their own size")
        self.me_own_act = action("Make This Its Own Size", self.own_scale_selected,
                                 "The size the selected component has now becomes its own size: new copies come like "
                                 "this, the other copies stay as they are")
        self._me_menus()
        return list(COMMANDS), self._me_functions()

    def _me_menus(self):
        menus = {a.menu().title().replace("&", ""): a.menu() for a in self.main_menu.actions() if a.menu()}

        def after(menu, anchor, *new):
            acts = menu.actions()
            at = acts.index(anchor) + 1 if anchor in acts else len(acts)
            before = acts[at] if at < len(acts) else None
            for a in new:
                menu.insertAction(before, a)

        def submenu(menu, title):
            return next((a.menu() for a in menu.actions() if a.menu() is not None
                         and a.menu().title().replace("&", "") == title), None)

        edit = menus.get("Edit")
        if edit is not None:
            after(edit, self.redo_act, self.me_repeat_act)
            edit.insertAction(self.copy_act, self.me_cut_act)
            after(edit, self.paste_act, self.me_inplace_act)
            after(edit, self.select_instances_act, self.me_swap_act, self.me_reset_act, self.me_own_act)
            select = getattr(self, "select_same_menu", None) or submenu(edit, "Select") or edit.addMenu("Select")
            for a in (self.me_shape_act, self.me_touching_act, self.me_invert_act):
                select.addAction(a)
            edit.aboutToShow.connect(self._me_sync_menu)
        tools = menus.get("Tools")
        if tools is not None:
            self.me_tools_menu = QtWidgets.QMenu("More Drawing and Corners", self)
            self.me_tools_menu.setToolTipsVisible(True)
            for mode in ("ellipse", "closedcurve", "onefillet", "onechamfer", "divideedge"):
                self.me_tools_menu.addAction(self.tool_actions[mode])
            # after the first of the app's own helpers: the drawing tools above keep SketchUp's order
            helper = next((a for a in tools.actions() if a.text().startswith("Auto 3D model")), None)
            after(tools, helper, self.me_tools_menu.menuAction())
        camera = submenu(menus["View"], "Camera") if menus.get("View") is not None else None
        if camera is not None:
            after(camera, getattr(self, "align_view_act", None), self.tool_actions["faceview"])

    def _me_functions(self) -> dict:
        return {
            "clipcut": lambda t="": self.cut_selection(),
            "inplace": lambda t="": self.paste_in_place(),
            "repeat": lambda t="": self.repeat_last(),
            "swap": self._me_swap_typed,
            "touching": lambda t="": self.select_touching(),
            "invert": lambda t="": self.select_inverted(),
            "sameshape": lambda t="": self.select_same_shape(),
            "ellipse": lambda t="": self._me_start("ellipse", t),
            "closedcurve": lambda t="": self._me_start("closedcurve", t),
            "fillet": lambda t="": self._me_start("onefillet", t),
            "chamfer": lambda t="": self._me_start("onechamfer", t),
            "divide": lambda t="": self._me_start("divideedge", t),
            "resetscale": lambda t="": self.reset_scale_selected(),
            "ownscale": lambda t="": self.own_scale_selected(),
            "faceview": lambda t="": self.look_at_face(),
        }

    def _me_ready(self) -> bool:
        return getattr(self, "_me_last_size", None) is not None

    def _me_say(self, text: str, undo: bool = False):
        text += " (Ctrl+Z to undo)" if undo else ""
        self.statusBar().showMessage(text)
        self.cmd_bar.log(text)

    def _me_sync_menu(self):
        groups = [self.project.group(i) for i in self.selected_group_ids()]
        self.me_swap_act.setEnabled(any(g.is_component for g in groups) and len(self.project.definitions) > 1)
        scaled = any(me.group_scale(g) is not None for g in groups)
        self.me_reset_act.setEnabled(scaled)
        self.me_own_act.setEnabled(scaled)
        has = self._has_selection()
        for a in (self.me_cut_act, self.me_touching_act, self.me_shape_act):
            a.setEnabled(has)

    # ------------------------------------------------------------------ typed commands, and Repeat
    def run_command(self, text) -> bool:
        text = str(text).strip()
        if not text or not self._me_ready():
            return super().run_command(text)
        head, _, rest = text.partition(" ")
        row = next((c for c in COMMANDS if head.lower() == c[0] or head.lower() in c[1].split()), None)
        if row is None:
            spec = cad.resolve_command(text) or cad.resolve_command(head)
            row = None if spec is None else next((c for c in COMMANDS if c[0] == spec.name), None)
        if row is None:
            done = super().run_command(text)
            if done:
                spec = cad.resolve_command(text) or cad.resolve_command(head)
                self._me_remember(("command", text, spec.title if spec is not None else head.upper()))
            return done
        if self.is_presenting:
            return False
        name, _aliases, _help, title = row
        self.cancel_command(quiet=True)
        self.cmd_bar.log(f"Command: {title.upper()}" + (f" {rest.strip()}" if rest.strip() else ""))
        if name == "repeat":
            return self.repeat_last()
        self._last_cmd = name
        self._me_functions()[name](rest.strip())
        self._me_remember(("command", text, title))
        if self.cmd_bar.edit.hasFocus():
            self.plotter.interactor.setFocus()
        return True

    def _tool_chosen(self, mode):
        super()._tool_chosen(mode)
        if self._me_ready() and mode not in NOT_REPEATED and self.click_mode == mode and mode in self.tool_actions:
            label = self.tool_labels.get(mode) or self.tool_actions[mode].text().replace("&", "")
            self._me_remember(("tool", mode, label))

    def _me_remember(self, what):
        self._me_last = what
        self.me_repeat_act.setText(f"Repeat {what[2]}".replace("&", "&&"))
        self.me_repeat_act.setEnabled(True)

    def repeat_last(self) -> bool:
        """Edit > Repeat: the last tool or typed command again (a typed one with what was typed after it)."""
        if self.is_presenting:
            return False
        if self._me_last is None:
            self._me_say("Nothing to repeat yet: use a tool or type a command first")
            return False
        kind, what, _name = self._me_last
        if kind == "command":
            return bool(self.run_command(what))
        self._tool_chosen(what)
        return self.click_mode == what

    # ------------------------------------------------------------------ cut and paste in place
    def cut_selection(self) -> bool:
        """Ctrl+X: copy the selection, then take it away (one undo step)."""
        from .clipboard_tools import _text_input_focused, snapshot_count, snapshot_selection

        if self.is_presenting or _text_input_focused():
            return False
        prj = self.project
        if getattr(self, "selected_roof", None) is not None and self.selected_roof_building() is not None:
            self._me_say("Cut takes whole buildings. Click the building's walls first, or press Delete to take off "
                         "just the roof")
            return False
        bids, mids = (set(x) for x in self._selection())
        if not bids and not mids:
            self._me_say("Select a building, model, or group to cut first")
            return False
        lb, lm = prj.locked_items()
        lm |= opening_fit.on_buildings(prj, bids & lb)  # a locked house keeps its doors
        n_locked = len(bids & lb) + len(mids & lm)
        bids, mids = bids - lb, mids - lm
        if not bids and not mids:
            self._me_say("What you selected is locked: unlock it first")
            return False
        snap = snapshot_selection(prj, bids, mids)
        snap["cut_extras"] = me.cut_extras(prj, bids, mids)
        n = snapshot_count(snap)
        prj.remove_items(bids, mids, holes=True)
        me.drop_finishes(prj, snap["cut_extras"])
        self._scene_clipboard = snap
        self._paste_count = -1  # its place is empty now: the first paste puts it back there
        self.hidden_models -= mids
        self.placed_list.setCurrentRow(-1)
        self._after_model_change(select=[])
        self._set_selection(set(), set())
        self._me_say(f"Cut {n} {'item' if n == 1 else 'items'}"
                     + (f", {n_locked} locked left" if n_locked else "") + " · Ctrl+V puts it back, Ctrl+Z undoes")
        return True

    def paste_selection(self, at_cursor: bool = False, target_pos=None) -> bool:
        before = len(self.project.buildings), len(self.project.models)
        done = super().paste_selection(at_cursor=at_cursor, target_pos=target_pos)
        snap = getattr(self, "_scene_clipboard", None)
        if done and snap and snap.get("cut_extras"):
            new = ([b.id for b in self.project.buildings[before[0]:]], [m.id for m in self.project.models[before[1]:]])
            if self._me_put_extras(snap, *new):
                self.render_model()
                self.render_dimensions()
        return done

    def _me_put_extras(self, snap, new_b, new_m) -> int:
        """Dimensions and finishes of what was cut, on the things just pasted (in the order they were copied)."""
        prj, src_b, src_m = self.project, snap["buildings"], snap["models"]
        if len(new_b) < len(src_b) or len(new_m) < len(src_m):
            return 0
        bmap = {b.id: i for b, i in zip(src_b, new_b)}
        mmap = {m.id: i for m, i in zip(src_m, new_m)}
        if src_b:
            a, b = src_b[0], prj.building(new_b[0])
            (ax, ay, *_), (bx, by, *_) = a.polygon.bounds, b.polygon.bounds
            shift = (bx - ax, by - ay, b.base_z - a.base_z)
        else:
            shift = prj.model(new_m[0]).matrix[:3, 3] - np.asarray(src_m[0].matrix, float)[:3, 3]
        n = me.put_extras(prj, snap["cut_extras"], bmap, mmap, shift)
        if n and snap["cut_extras"]["follow"]:
            prj._refresh_geotiff_textures()
        return n

    def paste_in_place(self) -> bool:
        """Ctrl+Alt+V: what was copied or cut, exactly where it was (one undo step)."""
        from .clipboard_tools import _text_input_focused, paste_snapshot, snapshot_count

        if self.is_presenting or _text_input_focused():
            return False
        snap = getattr(self, "_scene_clipboard", None)
        if snapshot_count(snap) == 0:
            self._me_say("Nothing to paste: select something and press Ctrl+C or Ctrl+X first")
            return False
        new_b, new_m = paste_snapshot(self.project, snap, offset=(0.0, 0.0, 0.0), parent_group=self.edit_context)
        if snap.get("cut_extras"):
            self._me_put_extras(snap, new_b, new_m)
        self._paste_count = max(0, getattr(self, "_paste_count", 0))  # its place is taken: Ctrl+V goes beside it
        self._after_model_change(select=list(new_b))
        self._set_selection(set(new_b), set(new_m))
        n = len(new_b) + len(new_m)
        self._me_say(f"Pasted {n} {'item' if n == 1 else 'items'} in place", undo=True)
        return True

    # ------------------------------------------------------------------ selecting
    def _me_ground(self) -> set:
        """The ground photos and map plates: everything stands on them, so they don't count as touching."""
        return {m.id for m in self.project.models if self._is_ground_model(m)}

    def select_inverted(self) -> bool:
        """Everything shown that isn't selected (inside the open group, when one is open)."""
        prj = self.project
        hb, hm = self._hidden_now()
        all_b, all_m = {b.id for b in prj.buildings} - hb, {m.id for m in prj.models} - hm
        if self.edit_context is not None:
            gb, gm = prj.group_items(self.edit_context)
            all_b, all_m = all_b & gb, all_m & gm
        bids, mids = self._selection()
        new_b, new_m = all_b - set(bids), all_m - set(mids)
        self._set_selection(new_b, new_m)
        self.plotter.render()
        n = len(new_b) + len(new_m)
        self._me_say(f"Selection inverted: {n} selected")
        return True

    def select_touching(self) -> bool:
        """The selection, everything touching it, everything touching that, and so on."""
        bids, mids = self._selection()
        if not bids and not mids:
            self._me_say("Select something first, then Everything touching")
            return False
        hb, hm = self._hidden_now()
        QtWidgets.QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            new_b, new_m = me.touching_items(self.project, bids, mids, hb, hm | (self._me_ground() - set(mids)),
                                             self.edit_context)
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        more = len(new_b | set(bids)) + len(new_m | set(mids)) - len(bids) - len(mids)
        self._set_selection(new_b | set(bids), new_m | set(mids))
        self.plotter.render()
        self._me_say(f"{more} more touching: {len(new_b) + len(new_m)} selected" if more else
                     "Nothing else touches the selection")
        return bool(more)

    def select_same_shape(self) -> bool:
        bids, mids = self._selection()
        if not bids and not mids:
            self._me_say("Select something first, then Same shape")
            return False
        hb, hm = self._hidden_now()
        new_b, new_m = me.same_shape_items(self.project, bids, mids, hb, hm, self.edit_context)
        more = len(new_b | set(bids)) + len(new_m | set(mids)) - len(bids) - len(mids)
        self._set_selection(new_b | set(bids), new_m | set(mids))
        self.plotter.render()
        self._me_say(f"{more} more with the same shape and size" if more else "Nothing else has this shape and size")
        return bool(more)

    # ------------------------------------------------------------------ components: swap, scale
    def _me_copies(self) -> list:
        return [i for i in self.selected_group_ids() if self.project.group(i).is_component]

    def swap_component_dialog(self) -> bool:
        ids = self._me_copies()
        if not ids:
            self._me_say("Select one or more copies of a component first")
            return False
        prj = self.project
        mine = {prj.group(i).definition for i in ids}
        names = sorted((d.name for d in prj.definitions if mine != {d.name}), key=str.lower)
        if not names:
            self._me_say("There is no other component in the model: make one first (G)")
            return False
        dlg = SwapDialog(self, names, len(ids), sum(len(prj.instances(n)) for n in mine))
        try:
            if dlg.exec() != QtWidgets.QDialog.Accepted:
                return False
            name, every = dlg.choice()
        finally:
            dlg.deleteLater()
        return name is not None and self.swap_components(name, every)

    def swap_components(self, name: str, every: bool = False) -> bool:
        """Put component *name* where the selected copies are (*every*: all copies of those components)."""
        try:
            done = me.swap_components(self.project, self._me_copies(), name, every)
        except ValueError as e:
            self._me_say(str(e))
            return False
        self._me_after_groups(done)
        self._me_say(f"Swapped {len(done)} {'copy' if len(done) == 1 else 'copies'} for '{name}'", undo=True)
        return True

    def _me_after_groups(self, gids):
        self._after_model_change()
        bids, mids = set(), set()
        for gid in gids:
            if self.project.group(gid) is not None:
                b, m = self.project.group_items(gid)
                bids |= b
                mids |= m
        self._set_selection(bids, mids)
        self.render_outlines()
        self._refresh_tray()

    def _me_swap_typed(self, text="") -> bool:
        text = text.strip()
        if not text:
            return self.swap_component_dialog()
        every = False
        names = {d.name.lower(): d.name for d in self.project.definitions}
        if text.lower() not in names and text.lower().startswith("all "):
            text, every = text[4:].strip(), True
        if text.lower() not in names:
            self._me_say(f"There is no component called '{text}'. SWAP alone shows the list")
            return False
        return self.swap_components(names[text.lower()], every)

    def reset_scale_selected(self) -> bool:
        return self._me_scale(me.reset_scale, "Reset Scale", "Back at its own size", "is at its own size already")

    def own_scale_selected(self) -> bool:
        return self._me_scale(me.own_scale, "Make This Its Own Size", "This is its own size now",
                              "has no scale to take over")

    def _me_scale(self, fn, title, done_text, none_text) -> bool:
        from ..solid_ops import _OneStep

        prj, ids = self.project, self.selected_group_ids()
        if not ids:
            self._me_say(f"{title} is for groups and components: select one first")
            return False
        scaled = [i for i in ids if me.group_scale(prj.group(i)) is not None]
        if not scaled:
            self._me_say(f"{prj.group_label(ids[0])} {none_text}" if len(ids) == 1 else
                         "They are at their own size already")
            return False
        done, seen, problem = [], set(), None
        with _OneStep(prj):
            for gid in scaled:
                g = prj.group(gid)
                if fn is me.own_scale and g.is_component and g.definition in seen:
                    continue  # one component has one own size: the first copy's
                try:
                    if fn(prj, gid):
                        done.append(gid)
                        seen.add(g.definition)
                except ValueError as e:
                    problem = str(e)
            if not done:
                prj._undo.pop()  # nothing changed: no undo step
        if not done:
            self._me_say(problem or none_text)
            return False
        self._me_after_groups(ids)
        self._me_say(done_text if len(done) == 1 else f"{done_text} ({len(done)})", undo=True)
        return True

    # ------------------------------------------------------------------ the click tools: the window's hooks
    def _su_tools_mode_changed(self, mode):
        super()._su_tools_mode_changed(mode)
        if self._me_ready():
            self._me_state = None
            self._me_size = {}

    def _tool_busy(self) -> bool:
        return bool(super()._tool_busy() or getattr(self, "_me_state", None) is not None)

    def _cad_click(self, x, y, ctrl=False) -> bool:
        if super()._cad_click(x, y, ctrl):
            return True
        if self.click_mode not in MODES or not self._me_ready():
            return False
        if self._axes_pick is not None or self._placing is not None:  # a component's axes or a copy to place go first
            return False
        self._last_mouse = (x, y)
        {"ellipse": self._me_ellipse_click, "closedcurve": self._me_curve_click, "onefillet": self._me_corner_click,
         "onechamfer": self._me_corner_click, "divideedge": self._me_divide_click,
         "faceview": self._me_face_click}[self.click_mode](x, y)
        return True

    def _su_draw_move(self, x, y) -> bool:
        if self.click_mode not in MODES or not self._me_ready():
            return super()._su_draw_move(x, y)
        st = self._me_state
        if self.click_mode == "ellipse" and st is not None:
            self._me_ellipse_preview(x, y)
        elif self.click_mode == "closedcurve" and st is not None:
            self._me_curve_preview(self._plan_point(x, y, st["points"][-1]))
        elif self.click_mode in CORNER_STYLE and st is None:
            self._me_show_corner(self._me_corner_at(x, y))
        elif self.click_mode == "divideedge" and st is None:
            self._me_show_edge(self._me_edge_at(x, y))
        return True

    def _su_draw_typed(self, text) -> bool:
        if self.click_mode not in MODES or not self._me_ready():
            return super()._su_draw_typed(text)
        fn = {"ellipse": self._me_ellipse_typed, "closedcurve": self._me_curve_typed,
              "onefillet": self._me_corner_typed, "onechamfer": self._me_corner_typed,
              "divideedge": self._me_divide_typed}.get(self.click_mode)
        return bool(fn is not None and fn(str(text).strip()))

    def _ext_finish(self) -> bool:
        if super()._ext_finish():
            return True
        st = getattr(self, "_me_state", None)
        if st is None:
            return False
        if self.click_mode == "closedcurve":
            self._me_curve_close()
            return True
        if self.click_mode == "ellipse":
            self._me_say("Click the next point, or type a radius")
            return True
        if self.click_mode in CORNER_STYLE or self.click_mode == "divideedge":
            last = self._me_last_size.get(self.click_mode)
            if last is None:
                self._me_say("Type a size first")
            elif self.click_mode == "divideedge":
                self._me_divide(*last)
            else:
                self._me_corner(last)
            return True
        return False

    def _me_start(self, mode, text="") -> bool:
        self._tool_chosen(mode)
        return self._su_draw_typed(text) if text else True

    def _me_clear(self):
        self._me_state = None
        self._cancel_drawing()

    def _me_z(self) -> float:
        return float(self._ground_overlay_z(self.project.ground_z(), 0.002))

    def _me_preview(self, ring, label, at=None):
        pts = np.asarray(ring, float)[:, :2]
        line = np.column_stack([pts, np.full(len(pts), self._me_z())])
        self._show_preview([line], [line[0] if at is None else np.array([at[0], at[1], self._me_z()])], [label])

    def _me_build(self, ring, what) -> bool:
        """The ring as a flat face, or a building when New height is set (one undo step)."""
        try:
            poly = me.footprint_of(ring, what)
        except ValueError as e:
            self._me_say(str(e))
            return False
        self._me_clear()
        return bool(self._create_building(poly))

    # ------------------------------------------------------------------ Ellipse
    def _me_sides(self) -> int:
        return max(8, int(self.circle_sides.value()))

    def _me_ellipse_click(self, x, y):
        st = self._me_state
        p = self._plan_point(x, y, None if st is None else st["centre"])
        if p is None:
            return
        if st is None:
            return self._me_ellipse_centre(p)
        d = np.asarray(p, float)[:2] - st["centre"][:2]
        if st["first"] is None:
            if np.linalg.norm(d) < 1e-3:
                return
            st["first"], st["turn"] = float(np.linalg.norm(d)), math.degrees(math.atan2(d[1], d[0]))
            self._hint(f"First radius {st['first']:.2f} m · click how wide it is, or type the second radius")
            return
        second = self._me_second_radius(p)
        if second < 1e-3:
            self._hint("Click away from the first radius, or type the second radius")
            return
        self._me_ellipse_make(second)

    def _me_ellipse_centre(self, p):
        both = self._me_size.get("ellipse")
        self._me_state = {"centre": np.asarray(p, float), "first": None, "turn": 0.0}
        self._last_pt = tuple(float(c) for c in p)
        if both is not None:
            self._me_state.update(first=both[0], turn=both[2])
            return self._me_ellipse_make(both[1])
        self._hint("Click the end of the first radius, or type it (6,4: both radii)")

    def _me_second_radius(self, p) -> float:
        st = self._me_state
        d = np.asarray(p, float)[:2] - st["centre"][:2]
        t = math.radians(st["turn"])
        return abs(float(-math.sin(t) * d[0] + math.cos(t) * d[1]))

    def _me_ellipse_make(self, second) -> bool:
        st = self._me_state
        try:
            ring = me.ellipse_ring(st["centre"], st["first"], second, st["turn"], self._me_sides())
        except ValueError as e:
            self._me_say(str(e))
            return False
        a, b = st["first"], float(second)
        if not self._me_build(ring, "ellipse"):
            return False
        self._me_say(f"Ellipse {a:.2f} by {b:.2f} m drawn", undo=True)
        return True

    def _me_ellipse_preview(self, x, y):
        st = self._me_state
        p = self._plan_point(x, y, st["centre"])
        if p is None:
            return
        c = st["centre"][:2]
        if st["first"] is None:
            r = float(np.linalg.norm(p[:2] - c))
            return self._me_preview([c, p[:2]], f"{r:.2f} m", p) if r > 1e-6 else None
        second = self._me_second_radius(p)
        if second > 1e-3:
            ring = me.ellipse_ring(c, st["first"], second, st["turn"], self._me_sides())
            self._me_preview(np.vstack([ring, ring[:1]]), f"{st['first']:.2f} x {second:.2f} m", p)

    def _me_ellipse_typed(self, text) -> bool:
        st = self._me_state
        n = parse_segments(text)
        if n is not None:
            self.circle_sides.setValue(max(8, n))
            self._me_say(f"Circles and ellipses now have {self.circle_sides.value()} sides")
            return True
        if st is None and text[:1] in "@<":
            return False
        try:
            parts = [t.strip() for t in text.replace("x", ",").split(",") if t.strip()]
            values = [cad.parse_length(t) for t in parts[:2]] + [cad.parse_angle(t) for t in parts[2:3]]
            if len(parts) > 3 or not values:
                raise cad.CadInputError("Type the two radii, like 6,4 (and a turn in degrees: 6,4,30)")
            if min(values[:2]) <= 0:
                raise cad.CadInputError("Both radii of an ellipse must be more than 0.")
        except cad.CadInputError as e:
            if text[:1].isalpha():
                return False  # another command
            self._me_say(str(e))
            return True
        if st is None:
            if len(values) == 1:
                self._me_say("Type both radii, like 6,4, or click the centre first")
                return True
            self._me_size["ellipse"] = (values[0], values[1], values[2] if len(values) > 2 else 0.0)
            self._me_say(f"Ellipse {values[0]:g} by {values[1]:g} m: click where its centre goes")
            self._hint("Click where the centre of the ellipse goes · Esc cancels")
            return True
        if len(values) == 1 and st["first"] is not None:
            self._me_ellipse_make(values[0])
            return True
        mouse = None if self._last_mouse is None else self._plan_point(*self._last_mouse, st["centre"])
        d = np.zeros(2) if mouse is None else np.asarray(mouse, float)[:2] - st["centre"][:2]
        if st["first"] is None:
            far = np.linalg.norm(d) > 1e-3 and len(values) == 1  # one radius goes where the mouse points
            st["turn"] = math.degrees(math.atan2(d[1], d[0])) if far else 0.0
        st["first"] = values[0]
        if len(values) == 1:
            self._hint(f"First radius {values[0]:.2f} m · click how wide it is, or type the second radius")
            return True
        if len(values) > 2:
            st["turn"] = values[2]
        self._me_ellipse_make(values[1])
        return True

    # ------------------------------------------------------------------ Smooth Closed Curve
    def _me_curve_click(self, x, y):
        st = self._me_state
        p = self._plan_point(x, y, None if st is None else st["points"][-1])
        if p is None:
            return
        if st is not None and len(st["points"]) >= 3 and self._me_on_first(x, y, p):
            self._me_curve_close()
            return
        self._me_curve_add(p)

    def _me_on_first(self, x, y, p) -> bool:
        """Is the click on the curve's first point (within 10 pixels of it on the screen)?"""
        first = self._me_state["points"][0][:2]
        here = self._ground_point(x, y)
        near = 1e-3
        for q in (self._ground_point(x + 10, y), self._ground_point(x, y + 10)):
            if here is not None and q is not None:
                near = max(near, float(np.linalg.norm(np.asarray(q, float)[:2] - np.asarray(here, float)[:2])))
        return min(np.linalg.norm(np.asarray(w, float)[:2] - first) for w in (p, here) if w is not None) <= near

    def _me_curve_add(self, p):
        p = np.asarray(p, float)[:3]
        if self._me_state is None:
            self._me_state = {"points": [p]}
        elif np.linalg.norm(p[:2] - self._me_state["points"][-1][:2]) < 1e-3:
            return
        else:
            self._me_state["points"].append(p)
        self._last_pt = tuple(float(c) for c in p)
        n = len(self._me_state["points"])
        self._me_curve_preview(None)
        self._hint(f"{n} point{'' if n == 1 else 's'} · click the next one"
                   + (" · Enter or the first point closes the curve" if n >= 3 else "") + " · u takes one back")

    def _me_curve_preview(self, cursor):
        pts = [q[:2] for q in self._me_state["points"]]
        if cursor is not None and np.linalg.norm(np.asarray(cursor, float)[:2] - pts[-1]) > 1e-3:
            pts.append(np.asarray(cursor, float)[:2])
        if len(pts) < 2:
            return
        if len(pts) == 2:
            return self._me_preview(pts, f"{np.linalg.norm(pts[1] - pts[0]):.2f} m", pts[-1])
        ring = me.smooth_ring(pts, self._me_curve_steps)
        self._me_preview(np.vstack([ring, ring[:1]]), f"{len(pts)} points", pts[-1])

    def _me_curve_close(self) -> bool:
        pts = self._me_state["points"]
        if len(pts) < 3:
            self._me_say("Click at least 3 points, then press Enter to close the curve")
            return False
        try:
            me.footprint_of(me.smooth_ring(pts, self._me_curve_steps), "curve")
        except ValueError as e:
            self._me_say(f"{e} Type u to take back the last point")
            return False
        n = len(pts)
        if not self._me_build(me.smooth_ring(pts, self._me_curve_steps), "curve"):
            return False
        self._me_say(f"Smooth curve through {n} points drawn", undo=True)
        return True

    def _me_curve_typed(self, text) -> bool:
        st = self._me_state
        n = parse_segments(text)
        if n is not None:
            self._me_curve_steps = min(max(n, 1), 64)
            self._me_say(f"{self._me_curve_steps} pieces between two points")
            if st is not None:
                self._me_curve_preview(None)
            return True
        if text.lower() == "u" and st is not None:
            st["points"].pop()
            if not st["points"]:
                self._me_clear()
            else:
                self._cancel_drawing()
                self._me_curve_preview(None)
            self._hint("The last point is gone · click the next one")
            return True
        if not text or text[0] not in "0123456789@-.+":
            return False
        try:
            self._me_curve_add(self._typed_point(text, None if st is None else st["points"][-1]))
        except cad.CadInputError as e:
            self._me_say(str(e))
        return True

    # ------------------------------------------------------------------ Round / Cut off one corner
    def _me_building_at(self, x, y, reach: float = 1.0):
        """(building, point) under the mouse, or the one whose footprint is nearest on the ground; None."""
        hit = self._model_hit(x, y)
        if hit is not None and hit.get("bid") is not None and hit.get("mid") is None:
            return self.project.building(hit["bid"]), np.asarray(hit["pos"], float)
        if hit is not None and not self._is_ground_model_hit(hit):
            return None
        p = self._ground_point(x, y)
        if p is None:
            return None
        hidden = self._hidden_now()[0]
        near = [(me.inside_or_near(b, p, reach), b) for b in self.project.buildings if b.id not in hidden]
        d, b = min(near, key=lambda q: q[0], default=(math.inf, None))
        return (b, p) if math.isfinite(d) else None

    def _me_corner_at(self, x, y):
        """(building, corner xy) for the mouse at (x, y), or None."""
        got = self._me_building_at(x, y)
        if got is None:
            return None
        q = me.nearest_corner(got[0], got[1][:2])
        return None if q is None else (got[0], q)

    def _me_show_corner(self, got):
        if got is None:
            if "preview" in self.plotter.actors:
                self._cancel_drawing()
            return
        b, q = got
        top = float(b.roof_z) + 0.3
        line = np.array([[q[0], q[1], b.base_z], [q[0], q[1], top]])
        self._show_preview([line], [line[1]], ["This corner"])

    def _me_corner_click(self, x, y):
        word = "radius" if CORNER_STYLE[self.click_mode] == "round" else "cut"
        hit = self._me_building_at(x, y)
        if hit is None:
            self._hint("Click a building near the corner")
            return
        if not self._loose(hit[0].id):
            self._me_say("That building is in a closed group: double-click the group first, then click the corner")
            return
        got = self._me_corner_at(x, y)
        if got is None:
            self._me_say("That building is round all the way: it has no corner")
            return
        self._me_state = {"bid": got[0].id, "xy": got[1]}
        self._me_show_corner(got)
        size = self._me_size.get(self.click_mode)
        if size is not None:
            self._me_corner(size)
            return
        last = self._me_last_size.get(self.click_mode)
        self._hint(f"Type the {word} and press Enter" + (f" · Enter alone: {last:g} m again" if last else ""))

    def _me_corner_typed(self, text) -> bool:
        if not text or text[0].isalpha():
            return False
        try:
            size = cad.parse_length(text)
            if size <= 0:
                raise cad.CadInputError("Type a size of more than 0")
        except cad.CadInputError as e:
            self._me_say(str(e))
            return True
        if self._me_state is None:
            self._me_size[self.click_mode] = size
            what = "round" if CORNER_STYLE[self.click_mode] == "round" else "cut off"
            self._me_say(f"{size:g} m: now click each corner to {what}")
            self._hint(f"{size:g} m: click each corner to {what} · Esc stops")
            return True
        self._me_corner(size)
        return True

    def _me_corner(self, size) -> bool:
        st, style = self._me_state, CORNER_STYLE[self.click_mode]
        try:
            me.cut_building_corner(self.project, st["bid"], st["xy"], size, style)
        except ValueError as e:
            self._me_say(str(e))  # the corner stays picked: another size can be typed
            return False
        self._me_last_size[self.click_mode] = float(size)
        self._me_clear()
        self._after_model_change(select=[st["bid"]])
        note = self.project.last_roof_note
        self._me_say((f"Corner rounded with a radius of {size:g} m" if style == "round" else
                      f"Corner cut off by {size:g} m") + (f" · {note}" if note else ""), undo=True)
        self._hint("Click the next corner, or Esc to stop")
        return True

    # ------------------------------------------------------------------ Divide an Edge
    def _me_face_under(self, x, y):
        """(building, its solid with the roof, face, point) under the mouse in a 3D view, or None. Unlike
        _face_under it also finds faces in a closed group: nothing is changed on them here."""
        if self._in_plan(x, y):
            return None
        hit = self._model_hit(x, y)
        if hit is None or hit.get("bid") is None or hit.get("mid") is not None:
            return None
        s = self.project.view_solid(hit["bid"])
        f = s.face_at(hit["pos"], hit["normal"], tol=0.1)
        if f is None:
            return None
        f = self._face_toward(s, f, hit["pos"], self._display_ray(x, y)[1])
        return self.project.building(hit["bid"]), s, f, np.asarray(hit["pos"], float)

    def _me_edge_at(self, x, y):
        face = self._me_face_under(x, y)
        if face is not None:
            b, s, f, p = face
            return me.edge_near(b, p, s, f)
        got = self._me_building_at(x, y)
        return None if got is None else me.edge_near(got[0], got[1])

    def _me_show_edge(self, edge):
        if edge is None:
            if "preview" in self.plotter.actors:
                self._cancel_drawing()
            return
        a, b = edge
        self._show_preview([np.vstack([a, b])], [(a + b) / 2], [f"{np.linalg.norm(b - a):.2f} m"])

    def _me_divide_click(self, x, y):
        edge = self._me_edge_at(x, y)
        if edge is None:
            self._hint("Click an edge of a building")
            return
        self._me_state = {"edge": edge}
        self._me_show_edge(edge)
        want = self._me_size.get("divideedge")
        if want is not None:
            self._me_divide(*want)
            return
        self._hint(f"The edge is {np.linalg.norm(edge[1] - edge[0]):.2f} m · type 4 (parts) or 2.5m (longest part)")

    def _me_divide_typed(self, text) -> bool:
        if not text or text[0].isalpha():
            return False
        try:
            value = cad.parse_length(text)
            if value <= 0:
                raise cad.CadInputError("Type a number of parts like 4, or a length like 2.5m")
        except cad.CadInputError as e:
            self._me_say(str(e))
            return True
        want = value, has_length_unit(text) or abs(value - round(value)) > 1e-9  # 2.5 parts: it means 2.5 m
        if self._me_state is None:
            self._me_size["divideedge"] = want
            self._me_say(("Parts of " + f"{value:g} m or less" if want[1] else f"{value:g} equal parts")
                         + ": now click the edges")
            return True
        self._me_divide(*want)
        return True

    def _me_divide(self, value, is_length) -> bool:
        a, b = self._me_state["edge"]
        length = float(np.linalg.norm(b - a))
        try:
            n = me.parts_for(length, value, is_length)
            new = me.divide_edge(self.project, a, b, n)
        except ValueError as e:
            self._me_say(str(e))
            return False
        self._me_last_size["divideedge"] = (value, is_length)
        self._me_clear()
        self.render_guides()
        self._me_say(f"{n} equal parts of {length / n:.3g} m: {new} guide points" if new else
                     "That edge is divided like this already", undo=bool(new))
        self._hint("Click the next edge, or Esc to stop")
        return True

    # ------------------------------------------------------------------ looking straight at a face
    def look_at_face(self) -> bool:
        """The nearest wall of the selected building; with nothing (or several things) selected, click a face."""
        bids, mids = self._selection()
        if len(bids) == 1 and not mids:
            s = self.project.view_solid(bids[0])
            f = me.nearest_wall(s, self._main_camera().GetPosition())
            if f is not None:
                return self._me_look(s.vertices[s.faces[f][0]], s.normal(f))
        self._tool_chosen("faceview")
        return True

    def _me_face_click(self, x, y) -> bool:
        got = self._me_face_at(x, y)
        if got is None:
            self._hint("Click a wall, a roof or a floor")
            return False
        self.set_mode("select")
        return self._me_look(*got)

    def _me_face_at(self, x, y):
        """(corner points, normal) of the face under the mouse: a building's face, or the flat part of a model there."""
        face = self._me_face_under(x, y)
        if face is not None:
            _b, s, f, _p = face
            return s.vertices[s.faces[f][0]], s.normal(f)
        if self._in_plan(x, y):
            return None
        hit = self._model_hit(x, y)
        if hit is None or hit.get("mid") is None:
            return None
        n, p = np.asarray(hit["normal"], float), np.asarray(hit["pos"], float)
        if float(n @ self._display_ray(x, y)[1]) > 0:
            n = -n
        V, F = self.project.model(hit["mid"]).world_mesh()
        T = V[F]
        flat = T[(np.abs((T - p) @ n) < 0.02).all(axis=1)]
        return (flat.reshape(-1, 3) if len(flat) else p[None] + np.eye(3)), n

    def _me_look(self, points, normal) -> bool:
        cam = self._main_camera()
        c, n, up, w, h = me.face_view(points, normal, cam.GetViewUp())
        view = self.main_view
        if view.kind != "3D":
            view.kind = "3D"
            self._build_view_bar()
            self.render_plan()
            cam = self._main_camera()
        size = view.renderer.GetSize()
        aspect = max(size[0], 1) / max(size[1], 1)
        half = max(h / 2, w / 2 / aspect, 0.25) * 1.15

        def aim():
            dist = half / math.tan(math.radians(max(cam.GetViewAngle(), 1.0)) / 2)
            cam.SetFocalPoint(*(float(v) for v in c))
            cam.SetPosition(*(float(v) for v in c + n * dist))
            cam.SetViewUp(*(float(v) for v in up))
            cam.SetParallelProjection(bool(getattr(self, "parallel_3d", False)))
            cam.SetParallelScale(half)
            view.renderer.ResetCameraClippingRange()
            view.fitted = True

        self._animate_main_camera(aim, animate=not self.synchronous)
        self._me_say("Looking straight at the face · View > Camera > Previous goes back")
        return True

    # ------------------------------------------------------------------ right-click menu
    def view_menu_at(self, x, y):
        menu = super().view_menu_at(x, y)
        if not self._me_ready():
            return menu
        got = self._me_face_at(x, y)
        first = next((a for a in menu.actions() if a.text() in ("Select All", self.select_all_act.text())), None)
        new = []
        if self._has_selection():
            self._me_sync_menu()
            new += [a for a in (self.me_swap_act, self.me_reset_act, self.me_own_act) if a.isEnabled()]
            copy = next((a for a in menu.actions() if a is self.copy_act), None)
            if copy is not None:
                menu.insertAction(copy, self.me_cut_act)
        if got is not None:
            look = QtGui.QAction("Look Straight at This Face", menu)
            look.triggered.connect(lambda *_: self._me_look(*got))
            new.append(look)
        for a in new:
            menu.insertAction(first, a)
        return menu
