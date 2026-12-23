"""Edges and faces that stand alone, for the main window: the 3D Line tool, faces from lines, Give It Thickness, the
curve commands, Lines Where Surfaces Cross, Ring, Loft, Smooth, Simplify and Soft Edges.

The geometry is in ../lines3d.py, face_make.py, mesh_cross.py, loft.py and smooth_mesh.py. A mixin that stands before
MoreTools in MainWindow's bases: it hands on with super() in every method it takes over. One entry point,
``_install_more_drawing()``: it adds a submenu under Tools and returns the typed commands. ``_pick``,
``_plan_select`` and ``_plan_overlay`` are in MainWindow's own body, so they are wrapped on the window itself.

Free lines have no surface, so the window draws them here (``_md_draw_lines``): each line model is one actor that is
put in ``model_actors`` / ``model_objs``, so Select, Move, sections and Hide treat it as any model. Only a few tools
can click them (PICK_MODES); the mouse may be a few pixels off.
"""
from __future__ import annotations

import contextlib
import math

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from .. import cad, face_make, group_tags, lines3d, loft, mesh_cross, smooth_mesh, soft_look, units
from ..modeling import line_ray_param
from .su_keys import parse_segments

LINE, THICK, RING = "line3d", "thickface", "ring3d"
# mode: (label, hint, what it does, steps, keys, icon)
MODES = {
    LINE: ("3D Line", "3D Line: click from point to point · arrow keys hold red, green or blue (Up) · type a length, "
                      "or 3,4,5 · Enter ends the line · a closed flat loop becomes a face",
           "Draw lines anywhere in space, from point to point.",
           ["Click the first point, or type it.", "Click the next points. They catch corners, middles, edges and faces.",
            "Press Enter (or double-click) to end the line, or click its start to close it."],
           ["Right / Left / Up: stay on the red, green or blue direction; Down lets go",
            "2.5: a length the way the mouse points", "@1,0,2 or <1,0,2>: a step from the last point",
            "3,4,5 or [3,4,5]: a place", "u: take back the last point · c: close"], "line"),
    THICK: ("Give It Thickness", "Give It Thickness: click a face, then click again or type how thick · Esc cancels",
            "Pull a face, or any open surface, into a solid.",
            ["Click a face made of lines, or an open surface.", "Move the mouse and click, or type how thick."],
            ["0.2: 20 cm; -0.2: the other way", "Esc: cancel"], "cube"),
    RING: ("Ring", "Ring: click the middle, then how big, then how thick · or type 2,0.3 · 48s: 48 sides",
           "Make a ring (a torus) lying flat.",
           ["Click the middle.", "Click how far the tube is from the middle, or type it.",
            "Click how thick the tube is, or type its radius."],
           ["2,0.3: both radii at once", "48s: 48 sides", "Esc: cancel"], "circle"),
}
PICK_MODES = {"select", "eraser", "movebld", "rotatebld", "scalebld", "paint"}  # the tools that can click a line
AXES = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}
AXIS_COLOUR = {"x": "#e11d48", "y": "#16a34a", "z": "#2563eb", "edge": "#d946ef"}
AXIS_WORD = {"x": "red", "y": "green", "z": "blue (up)", "edge": "held to the edge"}
KEY_AXIS = {Qt.Key_Right: "x", Qt.Key_Left: "y", Qt.Key_Up: "z", Qt.Key_Down: None}
NEAR_LINE = 7.0  # px: a click this close to a line is on it
NEAR_AXIS = 8.0  # px: the mouse this close to an axis through the last point is on it
LINE_WIDTH = 2.5
COMMANDS = (
    (LINE, "l3d freeline", "Draw lines in space: LINE3D, then click or type points (3,4,5), lengths, u (take back), c "
                           "(close).", "3D Line"),
    ("makeface", "facefromlines", "Make faces from the selected 3D lines that close a flat shape.", "Make Face"),
    ("thickness", "givethickness", "Give the selected faces a thickness: THICKNESS 0.2 (or -0.2 for the other way).",
     "Give It Thickness"),
    ("edgelines", "edgestolines", "3D lines along the edges of the selection.", "Lines along the Edges"),
    ("weldlines", "weld joinlines", "Join the selected 3D lines into one curve.", "Join Lines into a Curve"),
    ("breakcurve", "explodecurve", "Break the selected curves into separate straight lines.", "Break into Pieces"),
    ("dividecurve", "divideline", "Cut the selected 3D lines into equal parts: DIVIDECURVE 4.", "Divide a Line"),
    ("arccentre", "findcentre findcenter", "A guide point in the middle of the selected arcs and circles.",
     "Find the Middle of an Arc"),
    ("meetlines", "extendlines trimlines", "Extend or trim two selected 3D lines to where they cross (MEETLINES "
                                           "EXTEND: cut nothing off).", "Extend or Trim to the Crossing"),
    ("roundlines", "linefillet", "Round the corner between two 3D lines, or every corner of one: ROUNDLINES 0.5.",
     "Round the Corner between Lines"),
    ("crosslines", "intersectlines", "3D lines where the surfaces of the selected things cross.",
     "Lines Where Surfaces Cross"),
    ("ring", "torus donut", "A ring: RING 2,0.3 (its radius and the tube's), then click its middle.", "Ring"),
    ("loft", "skin", "A skin between the selected outlines, curves or faces: LOFT, LOFT 8 (smooth, in 8 steps), LOFT "
                     "ROUND (the last joins the first), LOFT OPEN (no ends).", "Loft"),
    ("smoothmodel", "subdivide", "Make the selected models smooth: SMOOTHMODEL 2 (1 to 4 levels), SMOOTHMODEL 2,30 "
                                 "(keep edges sharper than 30 degrees).", "Smooth"),
    ("simplifymodel", "decimate", "Fewer triangles in the selected models: SIMPLIFYMODEL 50% or SIMPLIFYMODEL 5000.",
     "Simplify"),
    ("softedges", "softenmodel", "Edges of the selected models that fold less than an angle look round: SOFTEDGES 30 "
                                 "(SOFTEDGES OFF: as the rest of the design).", "Soft Edges"),
    ("linesdxf", "savelines", "Save the selected 3D lines (or all of them) as a DXF file.", "Save 3D Lines"),
)


class AskDialog(QtWidgets.QDialog):
    """A few values for one command: *fields* are (key, label, kind, value, more), kind "number", "whole", "text" or
    "yes"."""

    def __init__(self, parent, title: str, note: str, fields, button: str):
        super().__init__(parent)
        self.setWindowTitle(title)
        v = QtWidgets.QVBoxLayout(self)
        text = QtWidgets.QLabel(note)
        text.setWordWrap(True)
        v.addWidget(text)
        form = QtWidgets.QFormLayout()
        v.addLayout(form)
        self._read = {}
        for key, label, kind, value, more in fields:
            if kind == "yes":
                w = QtWidgets.QCheckBox(label)
                w.setChecked(bool(value))
                form.addRow(w)
                self._read[key] = w.isChecked
            elif kind == "text":
                w = QtWidgets.QLineEdit(str(value))
                form.addRow(label, w)
                self._read[key] = w.text
            else:
                w = QtWidgets.QDoubleSpinBox() if kind == "number" else QtWidgets.QSpinBox()
                w.setRange(*more)
                w.setValue(value)
                form.addRow(label, w)
                self._read[key] = w.value
        buttons = QtWidgets.QDialogButtonBox()
        buttons.addButton(button, QtWidgets.QDialogButtonBox.AcceptRole)
        buttons.addButton("Cancel", QtWidgets.QDialogButtonBox.RejectRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        v.addWidget(buttons)
        self.setMinimumWidth(340)

    def values(self) -> dict:
        return {k: read() for k, read in self._read.items()}


def _addr(obj):
    return None if obj is None else obj.__this__


class MoreDrawing:
    """Mixed into MainWindow (see the module notes)."""

    _md_state = None  # the tool's clicks so far

    # ------------------------------------------------------------------ set-up
    def _install_more_drawing(self) -> tuple:
        from .. import gui as _gui
        from . import tray as _tray

        self._md_state = None
        self._md_busy = False
        self._md_ring = None  # (radius, tube) typed before the middle is clicked
        self._md_drawn = {}  # line model -> (what it was made from, its actor, its SceneObject)
        self._md_dashed = []  # (actor, its edges, dash style, box, step) of lines on dashed tags
        self._md_seg = None  # every drawn piece: (starts, ends, the model's place in model_actors, cell)
        self._md_snap = None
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
        self._md_usual_pick, self._pick = self._pick, self._md_pick
        self._md_usual_plan_select, self._plan_select = self._plan_select, self._md_plan_select
        self._md_usual_plan_overlay, self._plan_overlay = self._plan_overlay, self._md_plan_overlay
        self._md_menu()
        return list(COMMANDS), self._md_functions()

    def _md_menu(self):
        menu = self.md_menu = QtWidgets.QMenu("Lines, Faces and Curves", self)
        menu.setToolTipsVisible(True)
        runs = self._md_functions()

        def entry(text, name, tip):
            a = QtGui.QAction(text, self, toolTip=tip)
            a.triggered.connect(lambda *_: runs[name](""))
            menu.addAction(a)

        menu.addAction(self.tool_actions[LINE])
        entry("Make Face from Lines", "makeface", "The selected 3D lines that close a flat shape become faces")
        menu.addAction(self.tool_actions[THICK])
        entry("Lines along the Edges", "edgelines", "3D lines along the edges of the selected things")
        menu.addSeparator()
        entry("Join Lines into a Curve", "weldlines", "The selected lines that touch become one curve")
        entry("Break into Pieces", "breakcurve", "Each straight piece becomes a line of its own")
        entry("Divide into Equal Parts…", "dividecurve", "Cut the selected lines into equal parts")
        entry("Find the Middle of an Arc", "arccentre", "A guide point in the middle of arcs and circles")
        entry("Extend or Trim to the Crossing", "meetlines", "Two lines end where they cross")
        entry("Round the Corner…", "roundlines", "An arc between two lines, or at every corner of one")
        menu.addSeparator()
        entry("Lines Where Surfaces Cross", "crosslines", "3D lines where the selected things go through each other")
        menu.addSeparator()
        menu.addAction(self.tool_actions[RING])
        entry("Loft…", "loft", "A skin between two or more outlines, curves or faces")
        entry("Smooth…", "smoothmodel", "Round, soft shapes from simple ones")
        entry("Simplify…", "simplifymodel", "The selected models with fewer triangles")
        entry("Soft Edges…", "softedges", "Edges of the selected models that fold only a little look round")
        menu.addSeparator()
        entry("Save 3D Lines as DXF…", "linesdxf", "The selected lines, or all of them, as a 3D DXF file")
        tools = self._menu_named("Tools")
        acts = tools.actions()
        near = getattr(self, "me_tools_menu", None)
        helper = next((a for a in acts if a.text().startswith("Auto 3D model")), None)
        anchor = near.menuAction() if near is not None and near.menuAction() in acts else helper
        at = acts.index(anchor) + 1 if anchor in acts else len(acts)
        tools.insertMenu(acts[at] if at < len(acts) else None, menu)

    def _md_functions(self) -> dict:
        safe = self._md_safe
        return {
            LINE: lambda t="": self._md_start(LINE, t),
            "makeface": safe(self._md_make_face),
            "thickness": safe(self._md_thicken),
            "edgelines": safe(self._md_edge_lines),
            "weldlines": safe(self._md_weld),
            "breakcurve": safe(self._md_break),
            "dividecurve": safe(self._md_divide),
            "arccentre": safe(self._md_centres),
            "meetlines": safe(self._md_meet),
            "roundlines": safe(self._md_round),
            "crosslines": safe(self._md_cross),
            "ring": lambda t="": self._md_start(RING, t),
            "loft": safe(self._md_loft),
            "smoothmodel": safe(self._md_smooth),
            "simplifymodel": safe(self._md_simplify),
            "softedges": safe(self._md_soften),
            "linesdxf": safe(self._md_save_dxf),
        }

    def _md_safe(self, fn):
        def run(text="") -> bool:
            if self.is_presenting:
                return False
            try:
                return fn(str(text).strip()) is not False
            except (ValueError, OSError) as e:  # what cannot be done is said in plain words (CadInputError is one)
                self._md_say(str(e))
                return False

        return run

    def _md_ready(self) -> bool:
        return getattr(self, "_md_drawn", None) is not None

    def _md_say(self, text: str, undo: bool = False):
        text += " (Ctrl+Z to undo)" if undo else ""
        self.statusBar().showMessage(text)
        self.cmd_bar.log(text)

    def _md_len(self, metres: float) -> str:
        return units.format_length(metres, unit=getattr(self.project, "display_unit", "m"))

    def _md_ask(self, title, note, fields, button) -> dict | None:
        """The values typed in a small window; None when it was cancelled."""
        dlg = AskDialog(self, title, note, fields, button)
        try:
            return dlg.values() if dlg.exec() == QtWidgets.QDialog.Accepted else None
        finally:
            dlg.deleteLater()

    @contextlib.contextmanager
    def _md_wait(self):
        QtWidgets.QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            yield
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()

    def _md_done(self, mids, text, bids=()):
        self._items_after_change(list(bids), set(mids), "")
        self._md_say(text, undo=True)

    # ------------------------------------------------------------------ the commands on the selection
    def _md_make_face(self, _text=""):
        from .. import overlap

        prj = self.project
        before = (list(prj._undo), list(prj._redo), prj._rev)
        got = face_make.make_faces(prj, self._selection()[1])
        ok_ov, _dz_ov, ref_ov = overlap.check_new_items(
            prj, [], got["faces"], allow_stack=False, hidden=self._overlap_hidden()
        )
        if not ok_ov:
            prj.undo()
            prj._undo[:], prj._redo[:], prj._rev = before
            raise ValueError(f"{overlap.BLOCKED_MSG} ({ref_ov})" if ref_ov else overlap.BLOCKED_MSG)
        n = len(got["faces"])
        left = f" · {got['lines_left']} line(s) not part of a closed shape stay" if got["lines_left"] else ""
        self._md_done(got["faces"], (f"{n} faces made" if n > 1 else "Face made") + left)

    def _md_thicken(self, text=""):
        from .. import overlap

        mids = self._selection()[1]
        if not text:
            return self._md_start(THICK)
        prj = self.project
        before = (list(prj._undo), list(prj._redo), prj._rev)
        got = face_make.thicken(prj, mids, cad.parse_length(text))
        ok_ov, _dz_ov, ref_ov = overlap.check_new_items(
            prj, [], got["ids"], allow_stack=False, hidden=self._overlap_hidden()
        )
        if not ok_ov:
            prj.undo()
            prj._undo[:], prj._redo[:], prj._rev = before
            raise ValueError(f"{overlap.BLOCKED_MSG} ({ref_ov})" if ref_ov else overlap.BLOCKED_MSG)
        self._md_thick_done(got)

    def _md_thick_done(self, got):
        n = len(got["ids"])
        self._md_done(got["ids"], ("It is a solid now" if n == 1 else f"{n} solids made")
                      + (f" · {got['skipped']} left as they were: {got['problem']}" if got["skipped"] else ""))

    def _md_edge_lines(self, _text=""):
        bids, mids = self._selection()
        prj = self.project
        items = [("b", i) for i in sorted(bids)] + [("m", m.id) for m in prj.models if m.id in set(mids)
                                                    and not lines3d.is_lines(m)]
        if not items:
            raise ValueError("Select a building, a model or a face first.")
        runs = [r for kind, i in items for r in face_make.edges_of(prj, kind, i, self._md_soft_angle(kind, i))]
        if not runs:
            raise ValueError("There are no edges to draw here: the surface is all soft.")
        if sum(len(p) for p, _c in runs) > 200_000:
            raise ValueError("That is too many edges: select less, or Simplify the model first.")
        prj.checkpoint()
        m = lines3d.add_lines(prj, runs, "Edges")
        self._md_done([m.id], f"{len(lines3d.segments(runs)[0])} edges drawn as 3D lines: move them aside to see them")

    def _md_soft_angle(self, kind, i) -> float:
        own = self.project.soft_models.get(i) if kind == "m" else None
        return max(0.5, float(getattr(self, "soften_angle", 20.0) if own is None else own))

    def _md_weld(self, _text=""):
        ids = lines3d.weld(self.project, self._selection()[1])
        self._md_done(ids, "Joined into one curve" if len(ids) == 1 else f"{len(ids)} curves: these do not touch")

    def _md_break(self, _text=""):
        ids = lines3d.explode(self.project, self._selection()[1])
        self._md_done(ids, f"{len(ids)} separate lines now")

    def _md_divide(self, text=""):
        lines3d.picked_runs(self.project, self._selection()[1])  # (says so when no line is selected)
        if not text:
            got = self._md_ask("Divide into Equal Parts", "Cut each selected line into how many equal parts?",
                               [("n", "Parts", "whole", 4, (2, 1000))], "Divide")
            if got is None:
                return False
            text = str(got["n"])
        if not text.isdigit():
            raise ValueError("Type how many parts, like 4.")
        ids = lines3d.divide(self.project, self._selection()[1], int(text))
        self._md_done(ids, f"{len(ids)} equal lines now")

    def _md_centres(self, _text=""):
        prj = self.project
        found = lines3d.centres(lines3d.picked_runs(prj, self._selection()[1]))
        if not found:
            raise ValueError("No arc or circle found in the selected lines.")
        with _step(prj):
            for c, _r in found:
                prj.add_guide_point(c)
        self.render_guides()
        self._pp_invalidate()
        self._snap_cache = None
        radii = ", ".join(self._md_len(r) for _c, r in found[:4])
        self._md_say(f"{len(found)} guide point(s) put in the middle · radius {radii}"
                     + (" …" if len(found) > 4 else ""), undo=True)

    def _md_meet(self, text=""):
        got = lines3d.meet(self.project, self._selection()[1], trim=text.lower() not in ("extend", "notrim", "keep"))
        self._md_done(got["ids"], f"The lines meet now · first: {got['words'][0]} · second: {got['words'][1]}")

    def _md_round(self, text=""):
        lines3d.picked_runs(self.project, self._selection()[1])
        if not text:
            got = self._md_ask("Round the Corner", "An arc between the two selected lines, or at every corner of one.",
                               [("r", "Radius (like 0.5 or 50cm)", "text", "0.5", None)], "Round")
            if got is None:
                return False
            text = got["r"]
        got = lines3d.fillet(self.project, self._selection()[1], cad.parse_length(text),
                             per_turn=self.circle_sides.value())
        self._md_done(got["ids"], f"{got['corners']} corner(s) rounded"
                      + (f" · {got['sharp']} too tight for this radius stay" if got["sharp"] else ""))

    def _md_cross(self, _text=""):
        prj = self.project
        items = [it for it in self._solid_items() if it[0] != "m" or not lines3d.is_lines(prj.model(it[1]))]
        if not items:
            raise ValueError("Select two or more buildings or models that go through each other, or one that goes "
                             "through something else in the design.")
        others = []
        if len(items) == 1:  # with everything else that shows
            hb, hm = self._hidden_now()
            out_b, out_m = self.outside_context()
            mine_b, mine_m = (set(x) for x in self._selection())
            others = [("b", b.id) for b in prj.buildings if b.id not in hb | set(out_b) | mine_b]
            others += [("m", m.id) for m in prj.models if m.id not in hm | set(out_m) | mine_m
                       and not lines3d.is_lines(m) and not self._is_ground_model(m)]
        with self._md_wait():
            runs = mesh_cross.crossing_runs(prj, items, others)
        mid = mesh_cross.add_crossing(prj, runs)
        self._md_done([mid], f"{len(runs)} line(s) drawn where the surfaces cross")

    def _md_loft(self, text=""):
        prj, ids = self.project, self._selection()[1]
        runs, _used = loft.outlines_of(prj, ids)
        words = text.lower().replace(",", " ").split()
        if not words and len(runs) >= 2:
            closed = all(c for _p, c in runs)
            fields = [("steps", "Smooth steps between two (1: straight)", "whole", 1 if len(runs) < 3 else 8, (1, 64))]
            if closed:
                fields.append(("caps", "Close both ends", "yes", True, None))
            if len(runs) > 2:
                fields.append(("round", "Join the last one to the first", "yes", False, None))
            fields.append(("keep", "Keep the outlines", "yes", False, None))
            got = self._md_ask("Loft", f"A skin through the {len(runs)} selected outlines, in the order they lie.",
                               fields, "Make")
            if got is None:
                return False
        else:
            got = {"steps": next((int(w) for w in words if w.isdigit()), 1), "round": "round" in words,
                   "caps": "open" not in words, "keep": "keep" in words}
            odd = [w for w in words if not w.isdigit() and w not in ("round", "open", "keep")]
            if odd:
                raise ValueError("Type LOFT, then any of: a number of smooth steps, ROUND, OPEN, KEEP.")
        with self._md_wait():
            made = loft.add_loft(prj, ids, around=got.get("round", False), caps=got.get("caps", True),
                                 steps=got["steps"], keep=got["keep"])
        self._md_done([made["id"]], f"Loft made through {made['outlines']} outlines · "
                      + ("a closed solid" if made["solid"] else "an open surface: Give It Thickness makes it a solid"))

    def _md_smooth(self, text=""):
        bids, mids = self._selection()
        if not bids and not mids:
            raise ValueError("Select a model or a building first.")
        if not text:
            got = self._md_ask("Smooth", "Cut every face into four and move the corners to a smooth shape."
                               + (" A building becomes a model." if bids else ""),
                               [("levels", "Levels (each has 4 times the faces)", "whole", 2, (1, smooth_mesh.LEVELS)),
                                ("sharp", "Keep sharp edges", "yes", False, None),
                                ("angle", "Sharp: folds of more than (degrees)", "number", 30.0, (1.0, 180.0))],
                               "Smooth")
            if got is None:
                return False
            levels, keep = got["levels"], got["angle"] if got["sharp"] else None
        else:
            bits = [t.strip() for t in text.split(",")]
            if len(bits) > 2 or not bits[0].isdigit():
                raise ValueError("Type the levels (1 to 4), like 2, or 2,30 to keep edges sharper than 30 degrees.")
            levels, keep = int(bits[0]), cad.parse_angle(bits[1]) if len(bits) == 2 else None
        lines = {m.id for m in lines3d.line_models(self.project)}
        with self._md_wait():
            got = smooth_mesh.smooth(self.project, [i for i in mids if i not in lines], levels, keep, bids=sorted(bids))
        self._md_done(got["ids"], f"Smooth: {got['before']:,} triangles became {got['after']:,}")

    def _md_simplify(self, text=""):
        mids = self._selection()[1]
        n = sum(m.triangles for m in smooth_mesh._checked(self.project, mids))
        if not text:
            got = self._md_ask("Simplify", f"The selected models have {n:,} triangles. Keep how many? Open edges and "
                               "pictures stay as they are.",
                               [("keep", "A share (50%) or a number", "text", "50%", None)], "Simplify")
            if got is None:
                return False
            text = got["keep"].strip()
        word = text.replace(" ", "").replace(",", "")
        try:
            kw = {"share": float(word[:-1]) / 100.0} if word.endswith("%") else {"target": int(word)}
        except ValueError:
            raise ValueError("Type a share like 50%, or a number of triangles like 5000.") from None
        with self._md_wait():
            got = smooth_mesh.simplify(self.project, mids, **kw)
        self._md_done(got["ids"], f"Simplified: {got['before']:,} triangles became {got['after']:,}")

    def _md_soften(self, text=""):
        prj, mids = self.project, self._selection()[1]
        models = smooth_mesh._checked(prj, mids)
        if not text:
            now = prj.soft_models.get(models[0].id)
            got = self._md_ask("Soft Edges", "Edges of the selected models that fold less than this look round, and "
                               "their lines are not drawn. The shape itself stays.",
                               [("angle", "Degrees", "number", self._md_soft_angle("m", models[0].id),
                                 (0.0, 180.0)), ("off", "As the rest of the design", "yes", now is None, None)], "OK")
            if got is None:
                return False
            angle = None if got["off"] else got["angle"]
        else:
            angle = None if text.lower() in ("off", "none") else cad.parse_angle(text)
        n = smooth_mesh.soften(prj, [m.id for m in models], angle)
        if not n:
            self._md_say("They look like that already")
            return
        self._md_done(mids, "Edges as in the rest of the design" if angle is None
                      else f"Folds of up to {angle:g}° look round on {n} model(s)")

    def _md_save_dxf(self, text=""):
        prj = self.project
        ids = [m.id for m in lines3d.line_models(prj, self._selection()[1])] or None
        if ids is None and not lines3d.line_models(prj):
            raise ValueError("There are no 3D lines in this design yet.")
        path = text.strip('"')
        if not path:
            path, _f = QtWidgets.QFileDialog.getSaveFileName(self, "Save 3D lines", "lines.dxf", "DXF (*.dxf)")
        if not path:
            return False
        path = path if path.lower().endswith(".dxf") else path + ".dxf"
        n = lines3d.save_dxf(prj, path, ids, offset=prj.offset)
        self._md_say(f"{n} line(s) saved in {path}")

    # ------------------------------------------------------------------ drawing the lines in the view
    def _sketch_after_render(self):
        if self._md_ready():  # first: the section cut and the rest then see these actors too
            self._md_draw_lines()
            self._md_draw_soft()
        super()._sketch_after_render()

    def _md_line_colour(self, m, p) -> str | tuple:
        c = m.color if m.color is not None else p.color
        if self._before or c is None:
            return self._edge_colour_hex(self.view_style.outline)
        return tuple(int(v) for v in c[:3])

    def _md_draw_lines(self):
        from ..export import SceneObject
        from ..gui import FADED_OPACITY, lines_mesh
        from .tag_dashes import PATTERNS, pattern_lines

        prj, ren = self.project, self.plotter.renderer
        models = lines3d.line_models(prj)
        gone = set(self._md_drawn) - {m.id for m in models}
        for mid in gone:
            self.plotter.remove_actor(f"lines3d_{mid}", render=False)
            del self._md_drawn[mid]
        hid = self._hidden_now()[1]
        out = set(self.outside_context()[1])
        faded = set(self.faded_context()[1])
        dashed = self._dashed_tags()
        self._md_dashed, seg = [], []
        for m in models:
            old = self._md_drawn.get(m.id)
            if m.id in hid or (m.id in out and m.id not in faded):
                if old is not None:  # (kept, not in the view: back at once when it is shown again)
                    ren.RemoveActor(old[1])
                continue
            style = dashed.get(group_tags.tag_of(prj, "model", m.id)) if dashed else None
            key = (tuple(id(p.vertices) for p in m.parts), m.matrix.tobytes(), style, id(ren))
            if old is None or old[0] != key:
                runs = lines3d.runs_of(m)
                rows = [(P if not c else np.vstack([P, P[:1]])) for P, c in runs]
                mesh = lines_mesh(rows)
                V = np.vstack([m._to_world(p.vertices) for p in m.parts])
                base = np.cumsum([0] + [len(p.vertices) for p in m.parts])
                F = np.vstack([np.asarray(p.faces, np.int64) + k for p, k in zip(m.parts, base)])
                actor = self.plotter.add_mesh(mesh, name=f"lines3d_{m.id}", line_width=LINE_WIDTH, lighting=False,
                                              reset_camera=False, render=False, pickable=True)
                self._pull_line_in_front(actor)
                old = (key, actor, SceneObject(m.name, V, F, model_id=m.id), m.parts)  # (the parts keep the ids valid)
                self._md_drawn[m.id] = old
            _key, actor, obj, _parts = old
            if not ren.HasViewProp(actor):
                ren.AddActor(actor)
            actor.SetUserMatrix(None)
            actor.SetVisibility(True)
            actor.prop.color = self._md_line_colour(m, m.parts[0])
            actor.prop.opacity = FADED_OPACITY if m.id in out else 1.0
            a, b = obj.vertices[obj.faces[:, 0]], obj.vertices[obj.faces[:, 1]]
            if style in PATTERNS:
                box = (np.minimum(a, b).min(axis=0), np.maximum(a, b).max(axis=0))
                row = [actor, (a, b), style, box, None]
                self._md_dashed.append(row)
                self._md_dash(row, pattern_lines)
            if m.id in out:
                continue  # drawn faded, not clicked: not among the model's surfaces
            obj.color = None
            seg.append((a, b, np.full(len(a), len(self.model_actors)), np.arange(len(a))))
            self.model_actors.append(actor)
            self.model_objs.append(obj)
            self._model_meta.append((None, None, f"lines3d_{m.id}", None))
        self._md_seg = tuple(np.concatenate(x) for x in zip(*seg)) if seg else None

    def _md_dash(self, row, pattern_lines):
        from .tag_dashes import PATTERNS

        actor, (a, b), style, box, was = row
        step = self._back_edges_step(*box)
        if step == was:
            return False
        import pyvista as pv

        px, parts = PATTERNS[style]
        P, Q = pattern_lines(a, b, step * px / PATTERNS["Dashed"][0], parts)
        pts = np.empty((2 * len(P), 3))
        pts[0::2], pts[1::2] = P, Q
        k = np.arange(len(P)) * 2
        actor.GetMapper().SetInputData(pv.PolyData(pts, lines=np.column_stack([np.full(len(P), 2), k, k + 1]).ravel()))
        row[4] = step
        return True

    def _tag_dashes_settled(self):
        super()._tag_dashes_settled()
        from .tag_dashes import pattern_lines

        if self._md_ready() and any([self._md_dash(row, pattern_lines) for row in self._md_dashed]):
            self.plotter.render()

    def _md_draw_soft(self):
        """Models with a Soft Edges angle of their own: shaded with that angle."""
        soft = self.project.soft_models
        if not soft:
            return
        from ..gui import poly_mesh

        mine: dict = {}
        for actor, o in zip(self.model_actors, self.model_objs):
            if getattr(o, "model_id", None) in soft and len(o.faces):
                mine.setdefault(o.model_id, []).append((actor, o))
        for mid, rows in mine.items():
            if not soft_look.of(self.project, "m", mid)["smooth"]:
                continue  # its lines are hidden, its faces stay flat (Soften / Smooth without Smooth normals)
            base = np.cumsum([0] + [len(o.vertices) for _a, o in rows])
            V = np.vstack([o.vertices for _a, o in rows])
            F = np.vstack([np.asarray(o.faces, np.int64) + k for (_a, o), k in zip(rows, base)])
            if len(F) > 400_000:
                continue  # too heavy to work out at every redraw: drawn as the rest of the design
            _v, _f, _uv, normals = smooth_mesh.soft_mesh(V, F, None, soft[mid])
            at = 0
            for actor, o in rows:
                k = np.asarray(o.faces, np.int64).reshape(-1)
                mesh = poly_mesh(np.asarray(o.vertices, float)[k], np.arange(len(k)).reshape(-1, 3),
                                 None if o.uv is None or o.image is None else np.asarray(o.uv)[k])
                mesh.point_data.active_normals = normals[at:at + len(k)].astype(np.float32)
                at += len(k)
                actor.GetMapper().SetInputData(mesh)
                actor.GetProperty().SetInterpolationToPhong()

    def _model_edges(self, wanted=None) -> list:
        if not self._md_ready():
            return super()._model_edges(wanted)
        soft = self.project.soft_models
        plain = super()._model_edges(lambda m: not lines3d.is_lines(m) and m.id not in soft
                                     and (wanted is None or wanted(m)))
        usual = getattr(self, "soften_angle", 20.0)
        try:
            for mid, angle in soft.items():
                self.soften_angle = float(angle)
                plain += super()._model_edges(lambda m, i=mid: m.id == i and (wanted is None or wanted(m)))
        finally:
            self.soften_angle = usual
        return plain

    # ------------------------------------------------------------------ clicking a line
    def _md_scale(self, ren) -> float:
        """Pixels of the view for one of the screen's (1.0 on a plain screen)."""
        wide = int(self.plotter.interactor.width())
        rw = ren.GetRenderWindow()
        return max(1.0, rw.GetSize()[0] / wide) if rw is not None and wide > 0 else 1.0

    def _md_screen(self, ren, A, B) -> tuple:
        """(A, B, their places on the screen, which are in front): pieces are cut off where they go behind the eye."""
        cam = ren.GetActiveCamera()
        project = self._pp_make_projector(ren)
        ok = np.ones(len(A), bool)
        if not cam.GetParallelProjection():
            eye, way = np.array(cam.GetPosition()), np.array(cam.GetDirectionOfProjection())
            near = 1e-3 * float(cam.GetDistance())
            da, db = (A - eye) @ way - near, (B - eye) @ way - near
            ok = (da > 0) | (db > 0)
            cut_a, cut_b = (da <= 0) & ok, (db <= 0) & ok
            t = da / np.where(da == db, 1.0, da - db)
            A, B, M = A.copy(), B.copy(), A + (B - A) * t[:, None]
            A[cut_a], B[cut_b] = M[cut_a], M[cut_b]
        if project is None:
            return A, B, None, None, ok
        return A, B, project(A)[0], project(B)[0], ok

    def _md_line_at(self, x, y, actors=None):
        """(actor, cell, the point on the line, unit vector to the eye) of the nearest line under the mouse."""
        if self._md_seg is None:
            return None
        ren = self._renderer_at(x, y)
        A, B, who, cell = self._md_seg
        if actors is not None:
            here = {_addr(a) for a in actors}
            keep = np.array([_addr(a) in here for a in self.model_actors])[who]
            A, B, who, cell = A[keep], B[keep], who[keep], cell[keep]
        if not len(A) or self._pp_make_projector(ren) is None:
            return None
        A, B, a, b, ok = self._md_screen(ren, A, B)
        d, p = b - a, np.array([x, y], float)
        t = np.clip(((p - a) * d).sum(axis=1) / np.maximum((d ** 2).sum(axis=1), 1e-12), 0, 1)
        far = np.where(ok, np.linalg.norm(a + d * t[:, None] - p, axis=1), np.inf)
        k = int(np.argmin(far))
        if not far[k] <= NEAR_LINE * self._md_scale(ren):
            return None
        eye, way = self._display_ray(x, y)
        size = float(np.linalg.norm(B[k] - A[k]))
        u = (B[k] - A[k]) / max(size, 1e-12)
        q = A[k] + u * float(np.clip(line_ray_param(A[k], u, eye, way), 0.0, size))
        return self.model_actors[int(who[k])], int(cell[k]), q, -way

    def _md_pick(self, x, y, actors):
        """_pick (gui.py) with the lines: never in a tool's way, and easy to hit in the tools that can use them."""
        lines = {_addr(actor) for _k, actor, *_r in self._md_drawn.values()} if self._md_ready() else ()
        if not lines:
            return self._md_usual_pick(x, y, actors)
        mine = [a for a in actors if a is not None and _addr(a) in lines]
        hit = self._md_usual_pick(x, y, [a for a in actors if a is None or _addr(a) not in lines])
        if not mine or self.click_mode not in PICK_MODES:
            return hit
        found = self._md_line_at(x, y, mine)
        if found is None:
            return hit
        if hit is not None:
            eye, way = self._display_ray(x, y)
            surface, line = (float((np.asarray(p) - eye) @ way) for p in (hit[2], found[2]))
            if surface < line - max(0.02, 0.005 * abs(line)):
                return hit  # the line is behind it
        return found

    def _md_plan_overlay(self, v):
        """What a plan view draws besides the footprints: the lines too, as seen from the top."""
        return self._md_usual_plan_overlay(v) + [a for a, o in zip(self.model_actors, self.model_objs)
                                                 if self._md_is_line_obj(o)]

    def _md_plan_select(self, x, y, ctrl=False):
        found = self._md_line_at(x, y) if self._md_ready() else None
        if found is not None:
            obj = next(o for a, o in zip(self.model_actors, self.model_objs) if _addr(a) == _addr(found[0]))
            self._select_model(obj.model_id, toggle=ctrl)
            return True
        return self._md_usual_plan_select(x, y, ctrl)

    # ------------------------------------------------------------------ catching points
    @contextlib.contextmanager
    def _md_lines_hidden(self):
        """Inside, the line models count as hidden: their triangles are not what there is to catch."""
        ids = {m.id for m in lines3d.line_models(self.project)}
        usual = super()._hidden_now
        self.__dict__["_hidden_now"] = lambda: (lambda hb, hm: (hb, hm | ids))(*usual())
        try:
            yield
        finally:
            del self.__dict__["_hidden_now"]

    def _md_shown_lines(self) -> list:
        off = self._hidden_now()[1]
        return [m for m in lines3d.line_models(self.project) if m.id not in off]

    def _pp_scene_snap(self):
        models = self._md_shown_lines() if self._md_ready() else []
        if not models:
            return super()._pp_scene_snap()
        with self._md_lines_hidden():
            base = super()._pp_scene_snap()
        key = tuple((m.id, m.matrix.tobytes(), tuple(id(p.vertices) for p in m.parts)) for m in models)
        if self._md_snap is not None and self._md_snap[0] is base and self._md_snap[1] == key:
            return self._md_snap[2]
        from dataclasses import replace

        ends, mids, A, B, centres, own = [], [], [], [], [], ([], [], [], [])
        for m in models:
            who = ("model", m.id)
            runs = lines3d.runs_of(m)
            for P, _closed in runs:
                ends.append(P)
                own[0].extend([who] * len(P))
            a, b = lines3d.segments(runs)
            A.append(a)
            B.append(b)
            mids.append((a + b) / 2.0)
            own[1].extend([who] * len(a))
            own[2].extend([who] * len(a))
            got = [c for c, _r in lines3d.centres(runs)] if len(a) <= 2000 else []
            centres += got
            own[3].extend([who] * len(got))
        snap = replace(
            base, endpoints=np.vstack([base.endpoints, *ends]), midpoints=np.vstack([base.midpoints, *mids]),
            edges_a=np.vstack([base.edges_a, *A]), edges_b=np.vstack([base.edges_b, *B]),
            centers=np.vstack([base.centers, *[np.reshape(c, (1, 3)) for c in centres]]),
            endpoint_owners=(*base.endpoint_owners, *own[0]), midpoint_owners=(*base.midpoint_owners, *own[1]),
            edge_owners=(*base.edge_owners, *own[2]), center_owners=(*base.center_owners, *own[3]))
        self._md_snap = (base, key, snap, models)  # (the models keep the ids of the key valid)
        return snap

    def _snap_geometry(self):
        if not self._md_ready() or self._snap_cache is not None:
            return super()._snap_geometry()
        models = self._md_shown_lines()
        if not models:
            return super()._snap_geometry()
        with self._md_lines_hidden():
            segs, centres = super()._snap_geometry()
        a, b = lines3d.segments([r for m in models for r in lines3d.runs_of(m)])
        mine = cad._segment_array([((p[0], p[1]), (q[0], q[1])) for p, q in zip(a, b)
                                   if np.hypot(*(q - p)[:2]) > 1e-6])
        self._snap_cache = (np.vstack([segs, mine]) if len(segs) and len(mine) else mine if len(mine) else segs,
                            centres)
        return self._snap_cache

    def _pp_hover(self, x, y):
        if self.click_mode in (LINE, RING) and self._md_ready():
            return self._pp_last  # _md_point showed the dot already
        return super()._pp_hover(x, y)

    def _md_axis(self, name) -> np.ndarray:
        """The unit vector of an axis, turned with the drawing axes."""
        u = np.array(AXES[name])
        if name != "z":
            t = math.radians(self._infer_axes_angle())
            u = np.array([u[0] * math.cos(t) - u[1] * math.sin(t), u[0] * math.sin(t) + u[1] * math.cos(t), 0.0])
        return u

    def _md_point(self, x, y, base=None, own=()):
        """(point, the axis it is on or None, is it the start of the line?) under the mouse. *base*: the last point;
        *own*: the points of the line under way."""
        st = self._md_state or {}
        lock = st.get("lock")
        if self._in_plan(x, y):
            p = self._plan_point(x, y, base)
            return None if p is None else (np.asarray(p, float), None, False)
        ren = self._renderer_at(x, y)
        eye, way = self._display_ray(x, y)
        near = NEAR_AXIS * self._md_scale(ren)
        cursor = np.array([x, y], float)
        project = self._pp_make_projector(ren)
        surface = self._md_usual_pick(x, y, [a for a, o in zip(self.model_actors, self.model_objs)
                                             if not self._md_is_line_obj(o)
                                             and not (getattr(o, "model_id", None) is not None
                                                      and self._is_ground_model(self.project.model(o.model_id)))])
        spot = None if surface is None else surface[2]
        if len(own) and lock is None and project is not None:  # the line's own corners: its start closes it
            at, front = project(np.asarray(own, float))
            far = np.where(front, np.linalg.norm(at - cursor, axis=1), np.inf)
            k = int(np.argmin(far))
            if far[k] <= near:
                self._md_dot(own[k], "endpoint", "Start: closes the line" if k == 0 and len(own) > 2 else "Endpoint",
                             ren)
                return np.asarray(own[k], float), None, k == 0 and len(own) > 2
        hit = self.pinpoint_pick_3d(x, y, base=base, hit=spot, allow_face=True, show=False)
        if base is not None and lock is not None:
            u = self._edge_way_dir if lock == "edge" else self._md_axis(lock)
            if hit is not None and hit.kind not in ("on_face", "on_edge"):  # level with what the mouse is on
                t = float((np.asarray(hit.point) - base) @ u)
                self._pp_show_hit(hit, ren=ren)
            else:
                t = self._md_stepped(line_ray_param(base, u, eye, way))
                self._pp_show_hit(None)
            return base + u * t, lock, False
        if hit is not None and hit.kind not in ("on_face", "on_edge", "guide"):
            self._pp_show_hit(hit, ren=ren)
            return np.asarray(hit.point, float), None, False
        if base is not None and project is not None and getattr(self, "axis_snap_on", True):  # AXIS (F6) off: none
            best = None
            for name in "xyz":
                u = self._md_axis(name)
                if abs(float(u @ way)) > 0.985:
                    continue
                t = line_ray_param(base, u, eye, way)
                q = base + u * t
                at, front = project(q[None])
                far = float(np.linalg.norm(at[0] - cursor)) if front[0] else np.inf
                if far <= near and (best is None or far < best[0]):
                    best = (far, name, t, u)
            if best is not None:
                _far, name, t, u = best
                if hit is None or hit.kind != "on_edge":
                    t = self._md_stepped(t)
                if abs(t) > 1e-6:
                    self._pp_show_hit(None)
                    return base + u * t, name, False
        if hit is not None:
            self._pp_show_hit(hit, ren=ren)
            return np.asarray(hit.point, float), None, False
        self._pp_show_hit(None)
        if spot is not None:
            return np.asarray(spot, float), None, False
        z = float(self._ground_surface_z() if base is None else base[2])
        ground = base is None
        if abs(way[2]) > 0.03:
            t = (z - eye[2]) / way[2]
            if t > 0 and t < 1e5:
                q = eye + way * t
                return np.array([*self._snap_xy(q[:2]), float(self.project.ground_z()) if ground else z]), None, False
        if base is None:
            return None
        n = np.array([way[0], way[1], 0.0])  # looking level: an upright plane through the last point
        n /= max(np.linalg.norm(n), 1e-12)
        t = float((base - eye) @ n) / max(float(way @ n), 1e-9)
        return eye + way * t, None, False

    def _md_is_line_obj(self, o) -> bool:
        return getattr(o, "model_id", None) in self._md_drawn

    def _md_stepped(self, t: float) -> float:
        step = self._snap_step()
        return round(t / step) * step if step else float(t)

    def _md_dot(self, p, kind, label, ren):
        from ..pinpoint3d import PINPOINT_COLORS, PinpointHit

        self._pp_show_hit(PinpointHit(np.asarray(p, float), kind, label, PINPOINT_COLORS[kind], 0.0), ren=ren)

    # ------------------------------------------------------------------ the tools' hooks
    def _md_start(self, mode, text="") -> bool:
        if self.is_presenting:
            return False
        self._tool_chosen(mode)
        return self._su_draw_typed(text) if text and self.click_mode == mode else self.click_mode == mode

    def _su_tools_mode_changed(self, mode):
        super()._su_tools_mode_changed(mode)
        if self._md_ready() and not self._md_busy:
            st, self._md_state = self._md_state, None
            if mode != RING:
                self._md_ring = None
            if st is not None and st["mode"] == LINE and mode != LINE:  # another tool: what is drawn stays
                self._md_state = st
                self._md_finish_line()

    def _tool_busy(self) -> bool:
        return bool(super()._tool_busy() or self._md_state is not None)

    def escape_pressed(self):
        if self.click_mode == LINE and self._md_state is not None and not self.is_presenting:
            kept = len(self._md_state["pts"]) > 1
            self._md_finish_line()
            if not kept:
                self._cancel_drawing()
                self._md_say("Cancelled · Esc again goes back to Select")
            return
        super().escape_pressed()

    def _cut_interrupted(self) -> bool:
        """Undo, Redo or another project while a tool is in the middle of something."""
        if super()._cut_interrupted():
            return True
        st = self._md_state
        if st is None:
            return False
        if st["project"] is not self.project or st["mode"] != LINE:
            self._md_drop()
            return False if st["project"] is not self.project else True
        self._md_back()  # Ctrl+Z takes back the last point only
        QtCore.QTimer.singleShot(0, self, lambda: self._md_say("The last point was taken back"))
        return True

    def _md_forget_old(self):
        """Another project was opened while a tool was in the middle of something: that is gone."""
        if self._md_state is not None and self._md_state["project"] is not self.project:
            self._md_drop()

    def _md_drop(self):
        self._md_state = None
        self._cancel_drawing()

    def _cad_click(self, x, y, ctrl=False) -> bool:
        if super()._cad_click(x, y, ctrl):
            return True
        if self.click_mode not in MODES or not self._md_ready():
            return False
        if self._axes_pick is not None or self._placing is not None:  # a component's axes or a copy to place go first
            return False
        self._last_mouse = (x, y)
        self._md_forget_old()
        {LINE: self._md_line_click, THICK: self._md_thick_click, RING: self._md_ring_click}[self.click_mode](x, y)
        return True

    def _su_draw_move(self, x, y) -> bool:
        if self.click_mode not in MODES or not self._md_ready():
            return super()._su_draw_move(x, y)
        self._md_forget_old()
        {LINE: self._md_line_move, THICK: self._md_thick_move, RING: self._md_ring_move}[self.click_mode](x, y)
        return True

    def _su_draw_typed(self, text) -> bool:
        if self.click_mode not in MODES or not self._md_ready():
            return super()._su_draw_typed(text)
        text = str(text).strip()
        self._md_forget_old()
        if self._md_is_command(text):
            return False
        try:
            {LINE: self._md_line_typed, THICK: self._md_thick_typed, RING: self._md_ring_typed}[self.click_mode](text)
        except ValueError as e:  # (CadInputError is one)
            self._md_say(str(e))
        return True

    def _md_is_command(self, text) -> bool:
        """Is a word typed in a tool a command (MOVE), not a value or one of the tool's own words?"""
        head = text.lower().split(" ")[0]
        if not head.isalpha() or (self._md_state is not None and self.click_mode == LINE
                                  and head in ("u", "c", "close")):
            return False
        return head in getattr(self, "_more_runners", {}) or cad.resolve_command(head) is not None

    def _ext_finish(self) -> bool:
        if super()._ext_finish():
            return True
        st = self._md_state
        if st is None or self.click_mode not in MODES:
            return False
        if self.click_mode == LINE:
            self._md_finish_line()
        else:
            self._md_say("Click, or type a size")
        return True

    def arrow_lock(self, key) -> bool:
        if self.click_mode != LINE or key not in KEY_AXIS or self.is_presenting or not self._md_ready():
            return super().arrow_lock(key)
        st = self._md_state
        if st is None:
            self._md_say("Click the first point, then the arrows hold the line on the red, green or blue direction")
            return True
        axis = KEY_AXIS[key]
        if axis is None and self._line3d_down(st):  # along the edge under the mouse, or square to it (line_ways.py)
            return True
        st["lock"] = None if axis is None or st["lock"] == axis else axis
        self._md_say("The line goes any way" if st["lock"] is None
                     else f"Held on the {AXIS_WORD[st['lock']]} direction · the same arrow again lets go")
        if self._last_mouse is not None:
            self._md_line_move(*self._last_mouse)
        return True

    # ------------------------------------------------------------------ 3D Line
    def _md_line_click(self, x, y):
        st = self._md_state
        pts = [] if st is None else st["pts"]
        got = self._md_point(x, y, pts[-1] if pts else None, pts)
        if got is None:
            self._hint("Click on the ground, a building or a model")
            return
        p, axis, closes = got
        if closes:
            self._md_finish_line(closed=True)
        elif pts and np.linalg.norm(p - pts[-1]) < 1e-4:  # a double click, or the last corner again
            self._md_finish_line()
        else:
            self._md_line_add(p)
            self._md_line_move(x, y)

    def _md_line_add(self, p):
        p = np.asarray(p, float)
        if not np.all(np.isfinite(p)) or np.abs(p).max() > 1e8:
            raise ValueError("That place is too far away.")
        if self._md_state is None:
            self._md_state = {"mode": LINE, "project": self.project, "pts": [p], "lock": None, "way": None}
            self._hint("Click the next point · Right, Left or Up arrow: red, green, blue · type a length or @1,0,2")
        else:
            st = self._md_state
            if np.linalg.norm(p - st["pts"][-1]) < 1e-4:
                raise ValueError("That is the same place: give another point.")
            st["pts"].append(p)
            st["lock"] = None  # an arrow holds one piece
            self._hint("Click the next point · Enter ends the line · click its start to close it · u: one back")
        self._last_pt = tuple(float(c) for c in p)
        self._md_show_line()

    def _md_show_line(self, to=None, axis=None):
        pts = self._md_state["pts"]
        self._lp_preview(list(pts) + ([] if to is None else [to]))  # start / finish pins (ui/line_pins.py)
        if to is None:
            line = np.array(pts if len(pts) > 1 else [pts[0], pts[0]])
            self._show_preview([line], [pts[-1]], [f"{len(pts)} point" + ("s" if len(pts) > 1 else "")])
            return
        size = float(np.linalg.norm(to - pts[-1]))
        word = f" · {AXIS_WORD[axis]}" if axis else ""
        rise = abs(float(to[2] - pts[-1][2]))
        if axis is None and rise > 5e-3:
            word = f" · {self._md_len(rise)} {'up' if to[2] > pts[-1][2] else 'down'}"
        lines = [np.array(pts)] if len(pts) > 1 else [np.array([pts[-1], to])]
        self._show_preview(lines, [(to + pts[-1]) / 2.0], [self._md_len(size) + word],
                           active_line=[np.array([pts[-1], to])], active_color=AXIS_COLOUR.get(axis, "#00e5ff"))

    def _md_line_move(self, x, y):
        st = self._md_state
        pts = [] if st is None else st["pts"]
        got = self._md_point(x, y, pts[-1] if pts else None, pts)
        if st is None or got is None:
            return
        p, axis, _closes = got
        if np.linalg.norm(p - pts[-1]) < 1e-6:
            return
        st["way"] = (p - pts[-1]) / np.linalg.norm(p - pts[-1])
        self._md_show_line(p, axis)

    def _md_line_typed(self, text):
        st = self._md_state
        word = text.lower()
        if word == "u" and st is not None:
            self._md_back()
            return
        if word in ("c", "close") and st is not None:
            if len(st["pts"]) < 3:
                raise ValueError("Closing needs three points or more.")
            self._md_finish_line(closed=True)
            return
        last = None if st is None else st["pts"][-1]
        self.cmd_bar.log(f"3D Line: {text}")
        self._md_line_add(self._md_typed_point(text, last))

    def _md_typed_point(self, text, last) -> np.ndarray:
        body = text.strip()
        for left, right in ("<>", "[]"):
            if body.startswith(left):
                if not body.endswith(right) or body.count(",") != 2:
                    raise ValueError("Type three numbers, like <1,0,2> (a step) or [3,4,5] (a place).")
                body = ("@" if left == "<" else "") + body[1:-1]
        if not any(c in body for c in ",@<"):  # a length
            size = cad.parse_length(body)
            if last is None:
                raise ValueError("Click the first point, or type it, like 3,4,5.")
            if self._md_state["way"] is None:
                raise ValueError("Move the mouse to show which way, then type the length; or type a step like @1,0,2.")
            if abs(size) < 1e-4:
                raise ValueError("Type a length of more than 0.")
            return last + self._md_state["way"] * size
        if "<" in body and not body.startswith("@") and last is not None:
            body = "@" + body
        x, y, z = cad.parse_point(body, last=None if last is None else tuple(last))
        if z is None:
            z = self.project.ground_z() if last is None else last[2]
        return np.array([x, y, z], float)

    def _md_back(self):
        st = self._md_state
        st["pts"].pop()
        if not st["pts"]:
            self._md_drop()
            self._hint("Click the first point")
            return
        st["way"] = None
        self._md_show_line()

    def _md_finish_line(self, closed: bool = False):
        """The points become a line, or a face when they close a flat shape. One undo step."""
        st, self._md_state = self._md_state, None
        if st is None:
            return
        busy, self._md_busy = self._md_busy, True
        try:
            self._cancel_drawing()
            if st["project"] is not self.project or len(st["pts"]) < 2:
                return
            prj = self.project
            hidden = self._hidden_now()[1] | set(self.outside_context()[1])
            before = (list(prj._undo), list(prj._redo), prj._rev)
            prj.checkpoint()
            got = face_make.auto_face(prj, np.array(st["pts"]), closed, hidden)
            if got is not None and got["what"] == "there":
                prj._undo[:], prj._redo[:], prj._rev = before  # nothing changed
                self._md_say("That face is there already")
                return
            if got is None:
                m = lines3d.add_lines(prj, [(np.array(st["pts"]), closed)])
                m.source = lines3d.DRAWN  # its start and finish pins stay shown (ui/line_pins.py)
                runs = lines3d.runs_of(m)
                size = sum(lines3d.run_length(*r) for r in runs)
                text = f"3D line made · {self._md_len(size)} long" + (" · closed, but not flat: no face" if closed
                                                                     else "")
                self._md_done([m.id], text)
                return
            from .. import overlap

            ok_ov, dz_ov, ref_ov = overlap.check_new_items(
                prj, [], got["faces"], allow_stack=(got["what"] == "face"), hidden=self._overlap_hidden()
            )
            if not ok_ov:
                prj.undo()
                prj._undo[:], prj._redo[:], prj._rev = before
                self._after_model_change(select=[])
                self._overlap_notify_blocked(ref_ov)
                return
            if abs(dz_ov) > 1e-6 and ref_ov:
                text = f"{overlap.stacked_msg(ref_ov)} · Face made"
            else:
                text = {"face": "Face made: type THICKNESS 0.2 to make it a solid",
                        "cut": "Face made, cut out of the one round it",
                        "split": "The line cut the face in two"}[got["what"]]
            self._md_done(got["faces"], text)
        finally:
            self._md_busy = busy

    # ------------------------------------------------------------------ Give It Thickness
    def _md_open_surface(self, mid) -> bool:
        m = self.project.model(mid)
        if m is None or lines3d.is_lines(m) or m.id in self.project.locked_items()[1] or self._is_ground_model(m):
            return False
        if m.triangles > 200_000:
            return False
        from ..solid_ops import _closed, _welded

        return not _closed(*_welded(*m.world_mesh()))

    def _md_thick_click(self, x, y):
        st = self._md_state
        if st is not None:
            d = self._md_thick_at(x, y)
            return self._md_thick_go(d)
        hit = None if self._in_plan(x, y) else self._model_hit(x, y)
        mid = None if hit is None else hit.get("mid")
        if mid is None:
            self._hint("Click a face made of lines, or an open surface (Push/Pull does this on buildings)")
            return
        if not self._md_open_surface(mid):
            self._md_say("That is a closed solid already (or locked): this is for faces and open surfaces")
            return
        n = np.asarray(hit["normal"], float)
        V, F = self.project.model(mid).world_mesh()
        own = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        k = int(np.argmin(np.linalg.norm(V[F].mean(axis=1) - hit["pos"], axis=1)))
        flip = -1.0 if own[k] @ n < 0 else 1.0  # thicken's own "up" side against the one looked at
        edges = face_make.edges_of(self.project, "m", mid, 30.0)
        self._md_state = {"mode": THICK, "project": self.project, "mid": mid, "at": np.asarray(hit["pos"], float),
                          "n": n, "flip": flip, "edges": [np.vstack([P, P[:1]]) if c else P for P, c in edges][:400]}
        self._hint("Move the mouse and click, or type how thick (like 0.2)")

    def _md_thick_at(self, x, y) -> float:
        st = self._md_state
        eye, way = self._display_ray(x, y)
        return self._md_stepped(line_ray_param(st["at"], st["n"], eye, way))

    def _md_thick_move(self, x, y):
        st = self._md_state
        if st is None:
            return
        d = self._md_thick_at(x, y)
        st["way"] = 1.0 if d >= 0 else -1.0
        off = st["n"] * d
        sides = [np.array([P[0], P[0] + off]) for P in st["edges"]]
        self._show_preview([P + off for P in st["edges"]] + sides, [st["at"] + off], [self._md_len(abs(d))])

    def _md_thick_typed(self, text):
        from .. import overlap

        d = cad.parse_length(text)
        st = self._md_state
        if st is None:
            prj = self.project
            before = (list(prj._undo), list(prj._redo), prj._rev)
            got = face_make.thicken(prj, self._selection()[1], d)
            ok_ov, _dz_ov, ref_ov = overlap.check_new_items(
                prj, [], got["ids"], allow_stack=False, hidden=self._overlap_hidden()
            )
            if not ok_ov:
                prj.undo()
                prj._undo[:], prj._redo[:], prj._rev = before
                raise ValueError(f"{overlap.BLOCKED_MSG} ({ref_ov})" if ref_ov else overlap.BLOCKED_MSG)
            self.set_mode("select")
            self._md_thick_done(got)
            return
        self._md_thick_go(d * st.get("way", 1.0))

    def _md_thick_go(self, d):
        from .. import overlap

        st = self._md_state
        prj = self.project
        before = (list(prj._undo), list(prj._redo), prj._rev)
        try:
            got = face_make.thicken(prj, [st["mid"]], d * st["flip"])
        except ValueError as e:
            self._md_say(str(e))
            return
        ok_ov, _dz_ov, ref_ov = overlap.check_new_items(
            prj, [], got["ids"], allow_stack=False, hidden=self._overlap_hidden()
        )
        if not ok_ov:
            prj.undo()
            prj._undo[:], prj._redo[:], prj._rev = before
            self._after_model_change()
            self._overlap_notify_blocked(ref_ov)
            return
        self._md_drop()
        self._md_thick_done(got)

    # ------------------------------------------------------------------ Ring
    def _md_ring_point(self, x, y, centre) -> float | None:
        """How far from the middle the mouse is, on the level of the ring."""
        eye, way = self._display_ray(x, y)
        if abs(way[2]) < 0.03:
            return None
        t = (centre[2] - eye[2]) / way[2]
        return None if t <= 0 else float(np.hypot(*(eye + way * t - centre)[:2]))

    def _md_ring_click(self, x, y):
        st = self._md_state
        if st is None:
            got = self._md_point(x, y)
            if got is None:
                self._hint("Click on the ground, a building or a model")
                return
            if self._md_ring is not None:
                self._md_ring_make(got[0], *self._md_ring)
                return
            self._md_state = {"mode": RING, "project": self.project, "centre": got[0], "r": None}
            self._hint("Click how far the tube is from the middle, or type it · 2,0.3: both sizes")
            return
        d = self._md_ring_point(x, y, st["centre"])
        if d is not None:
            self._md_ring_size(self._md_stepped(d) if st["r"] is None else self._md_stepped(abs(d - st["r"])))

    def _md_ring_size(self, value: float):
        st = self._md_state
        if not value > 0:
            self._md_say("Use a size of more than 0")
        elif st["r"] is None:
            st["r"] = value
            self._hint(f"Radius {self._md_len(value)} · click how thick the tube is, or type its radius")
        else:
            self._md_ring_make(st["centre"], st["r"], value)

    def _md_ring_move(self, x, y):
        st = self._md_state
        if st is None:
            self._md_point(x, y)
            return
        d = self._md_ring_point(x, y, st["centre"])
        if d is None or d <= 1e-6:
            return
        a = np.linspace(0, 2 * math.pi, 49)
        ring = np.column_stack([np.cos(a), np.sin(a), np.zeros(49)])
        if st["r"] is None:
            self._show_preview([st["centre"] + ring * d], [st["centre"]], [self._md_len(d)])
        else:
            tube = min(abs(d - st["r"]), st["r"])
            up = np.array([0, 0, tube])
            self._show_preview([st["centre"] + up + ring * (st["r"] - tube), st["centre"] + up + ring * (st["r"] + tube)],
                               [st["centre"] + up], [self._md_len(tube)])

    def _md_ring_typed(self, text):
        n = parse_segments(text)
        if n is not None:
            self.circle_sides.setValue(n)
            self._md_say(f"{self.circle_sides.value()} sides")
            return
        if "," in text:
            sizes = [cad.parse_length(t) for t in text.split(",")]
            if len(sizes) != 2:
                raise ValueError("Type two sizes, like 2,0.3: the ring's radius and the tube's.")
            loft.ring_mesh(*sizes, 8, 8)  # says what is wrong with them
            if self._md_state is None:
                self._md_ring = tuple(sizes)
                self._hint("Click the middle of the ring")
            else:
                self._md_ring_make(self._md_state["centre"], *sizes)
            return
        if self._md_state is None:
            raise ValueError("Click the middle first, or type both sizes, like 2,0.3.")
        self._md_ring_size(cad.parse_length(text))

    def _md_ring_make(self, centre, r, tube):
        n = int(self.circle_sides.value())
        try:
            mid = loft.add_ring(self.project, centre, r, tube, sides=max(n, 8), around=max(8, n // 2))
        except ValueError as e:
            self._md_say(str(e))
            return
        self._md_drop()
        self._md_ring = None
        self._md_done([mid], f"Ring made · {self._md_len(r)} and {self._md_len(tube)}")

    def merge_selected(self) -> bool:
        mids = self._selection()[1]
        lines = lines3d.line_models(self.project, mids)
        if lines and (len(lines) < len(mids) or self._selection()[0]):
            self._md_say("3D lines and solid things do not merge into one model: use Make Group to keep them together")
            return False
        if len(lines) > 1:  # (the usual way gives the parts other names)
            parts = lines3d.line_parts(lines3d.picked_runs(self.project, mids), lines3d._colour(lines[0]))
            return bool(self._md_safe(lambda _t: self._md_done(
                lines3d.swap_models(self.project, mids, [parts]), f"{len(lines)} lines are one thing now"))())
        return super().merge_selected()

    # ------------------------------------------------------------------ right-click
    def _ext_context_items(self, menu):
        super()._ext_context_items(menu)
        if not self._md_ready():
            return
        _bids, mids = self._selection()
        lines = lines3d.line_models(self.project, mids)
        runs = self._md_functions()
        if lines:
            menu.addSeparator()
            menu.addAction("Make Face from Lines", lambda: runs["makeface"](""))
            if len(lines) > 1:
                menu.addAction("Join Lines into a Curve", lambda: runs["weldlines"](""))
            menu.addAction("Break into Pieces", lambda: runs["breakcurve"](""))
        elif len(mids) == 1 and self._md_open_surface(mids[0]):
            menu.addSeparator()
            menu.addAction("Give It Thickness", lambda: self._md_thick_ask())

    def _md_thick_ask(self):
        got = self._md_ask("Give It Thickness", "How thick? A number below 0 goes the other way.",
                           [("d", "Thickness (like 0.2 or 20cm)", "text", "0.2", None)], "OK")
        return False if got is None else self._md_functions()["thickness"](got["d"])


def _step(prj):
    from ..solid_ops import _OneStep

    return _OneStep(prj)
