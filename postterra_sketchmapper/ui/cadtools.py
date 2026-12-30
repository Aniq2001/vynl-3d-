"""Drafting tools for the main window: the command line, typed coordinates, object snaps and Ortho, imported 3D
models (selection, highlight, import / export) and layers.

MainWindow mixes this in (``class MainWindow(CadTools, QMainWindow)``) and calls the ``_cad_*`` hooks from its
click, mouse-move and drag code. A command runs step by step: each step asks for a point, a number, an angle, a
choice or a selection, answered by a click in the 3D view or by typing in the command line (``10,5``, ``@3,4``,
``@10<30``, or just a distance in the direction of the mouse).
"""
from __future__ import annotations

import inspect
import math
from pathlib import Path

import numpy as np
import pyvista as pv
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from .. import cad
from .. import depth_order
from .. import group_tags
from .. import line_erase
from .. import opening_fit
from .. import overlap
from .. import rectdraw as rd
from ..cad import CadInputError
from ..other_models import EXTS as OWN_EXTS
from ..other_models import IFC_EXTS, NO_UNIT

UNITS = (("Auto (as the file says, else metres)", None), ("Metres", 1.0), ("Centimetres", 0.01),
         ("Millimetres", 0.001), ("Inches", 0.0254), ("Feet", 0.3048))
TOGGLES = (("SNAP", "F9", "Snap to the grid step and to corners"), ("GRID", "F7", "Show the ground grid"),
           ("ORTHO", "F8", "Keep lines straight along X or Y"),
           ("AXIS", "F6", "Snap lines onto the red, green and blue axes (the arrow keys still hold one)"))
SNAP_COLOUR = "#22c55e"
NEAR_GROUND = 1.0  # m: a dot on an edge this near the ground is where a shape drawn on the ground goes
PULL_PX, HOLD_PX = 15, 20  # a line is pulled onto an axis or along an edge this near on the screen, and held to this
TYPE_KEYS = set("0123456789@-.,<+/*")  # / and * start SketchUp's /5 and *5 arrays


def _saved_axis_snap() -> bool:
    """AXIS (axis snapping) as it was left last time: on unless it was turned off."""
    try:
        from .store import settings

        return bool(settings().value("axis_snap", True, type=bool))
    except Exception:  # noqa: BLE001
        return True


def model_exts() -> list:
    from .. import loaders
    return sorted(loaders.MODEL_EXTS | loaders.OWN_EXTS)


def export_formats() -> dict:
    from .. import export
    return dict(getattr(export, "EXPORT_FORMATS", {".obj": "Wavefront OBJ", ".glb": "glTF binary"}))


def model_filter() -> str:
    globs = " ".join(f"*{e}" for e in model_exts())
    return f"3D models ({globs});;All files (*)"


def _map_file(path) -> str | None:
    """'kmz' for a Google Earth file (KMZ, KML), 'gdb' for an Esri File Geodatabase, else None. Picked in Import 3D
    model, they come in through their own import, so their models and outlines go to their place on the map."""
    if Path(path).suffix.lower() in (".kmz", ".kml"):
        return "kmz"
    from ..gdb_import import is_gdb_path

    return "gdb" if is_gdb_path(path) else None


def _lines(polylines) -> pv.PolyData:
    pts, cells, n = [], [], 0
    for pl in polylines:
        pl = np.asarray(pl, float)
        pts.append(pl)
        cells += [len(pl), *range(n, n + len(pl))]
        n += len(pl)
    return pv.PolyData(np.vstack(pts), lines=np.array(cells)) if pts else pv.PolyData()


def _box_edges(lo, hi):
    (x0, y0, z0), (x1, y1, z1) = lo, hi
    c = np.array([[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
                  [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]])
    return [c[[0, 1, 2, 3, 0]], c[[4, 5, 6, 7, 4]], *[c[[i, i + 4]] for i in range(4)]]


def _marker(kind, x, y, z, s):
    """Small 2D shapes (lines on the ground) for the snap marker, like CAD programs draw them."""
    shape = cad.SNAP_MARKERS.get(kind, "square")
    P = lambda pts: np.array([[x + a * s, y + b * s, z] for a, b in pts])
    if shape == "square":
        return [P([(-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1)])]
    if shape == "triangle":
        return [P([(-1, -0.8), (1, -0.8), (0, 1), (-1, -0.8)])]
    if shape == "circle":
        t = np.linspace(0, 2 * np.pi, 25)
        return [P(list(zip(np.cos(t), np.sin(t))))]
    if shape == "x":
        return [P([(-1, -1), (1, 1)]), P([(-1, 1), (1, -1)])]
    if shape == "perp":
        return [P([(-1, 1), (-1, -1), (1, -1)]), P([(-1, 0), (0, 0), (0, -1)])]
    return [P([(-1, 1), (1, 1), (-1, -1), (1, -1), (-1, 1)])]  # hourglass: nearest


class _Ask:
    """What the running command is waiting for."""

    def __init__(self, kind, prompt, base=None, default=None, options=None, unit="length", optional=False):
        self.kind, self.prompt, self.base, self.default = kind, prompt, base, default
        self.options, self.unit, self.optional = options or [], unit, optional

    def full_prompt(self) -> str:
        text = self.prompt
        if self.options:
            text += " [" + "/".join(label for _key, label in self.options) + "]"
        if self.default is not None:
            shown = self.default if isinstance(self.default, str) else f"{self.default:g}"
            text += f" <{shown}>"
        return text


class CommandLineEdit(QtWidgets.QLineEdit):
    """The typing box: Enter, Esc and the arrow keys belong to it, not to the window's shortcuts."""

    submitted = QtCore.Signal(str)
    cancelled = QtCore.Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.history: list[str] = []
        self._hist_pos = 0
        names = sorted({c.name for c in cad.COMMANDS} | {a for c in cad.COMMANDS for a in c.aliases}
                       | {"escanim", "escalatoranim", "tiffstudio", "photoshop",
                          "copytex", "sampletex", "pastetex", "maptex",
                          "dormer", "cupola", "multitier",
                          "freehand", "arccenter", "pie", "outliner", "fog",
                          "twopoint", "2pp", "hide", "unhide", "unhideall",
                          "tagfolder", "sketchup", "sketchupmode",
                          "postex", "texpos", "importimg", "placeimg"})
        self._base_commands = list(names)
        comp = QtWidgets.QCompleter(names, self)
        comp.setCaseSensitivity(Qt.CaseInsensitive)
        comp.setCompletionMode(QtWidgets.QCompleter.InlineCompletion)
        self.setCompleter(comp)

    def set_extra_commands(self, extra_names) -> None:
        """Refresh inline command autocomplete with active plugin CAD commands."""
        merged = sorted(
            set(self._base_commands)
            | {str(n).strip().lower() for n in (extra_names or ()) if str(n).strip()}
        )
        comp = QtWidgets.QCompleter(merged, self)
        comp.setCaseSensitivity(Qt.CaseInsensitive)
        comp.setCompletionMode(QtWidgets.QCompleter.InlineCompletion)
        self.setCompleter(comp)

    def event(self, e):
        if e.type() == QtCore.QEvent.ShortcutOverride and (
                e.key() in (Qt.Key_Return, Qt.Key_Enter, Qt.Key_Escape, Qt.Key_Up, Qt.Key_Down)
                or (e.key() == Qt.Key_Space and bool(self.text().strip()))):
            e.accept()
            return True
        return super().event(e)

    def keyPressEvent(self, e):
        key = e.key()
        if key in (Qt.Key_Return, Qt.Key_Enter):
            text = self.text()
            if text.strip():
                self.history.append(text.strip())
            self._hist_pos = len(self.history)
            self.submitted.emit(text)
            return
        if key == Qt.Key_Escape:
            self.clear()
            self.cancelled.emit()
            return
        if key in (Qt.Key_Up, Qt.Key_Down) and self.history:
            self._hist_pos = max(0, min(len(self.history), self._hist_pos + (-1 if key == Qt.Key_Up else 1)))
            self.setText(self.history[self._hist_pos] if self._hist_pos < len(self.history) else "")
            return
        super().keyPressEvent(e)


class CommandBar(QtWidgets.QWidget):
    """One row in the status row (compact, 2026-12-11): the history button, the prompt, the typing box and the
    drafting toggles. The history of messages opens above the row on request (and for HELP); each new message also
    shows as the status message (``logged``)."""

    toggled = QtCore.Signal(str, bool)
    logged = QtCore.Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("CommandBar")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Fixed)  # the views get the room
        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(0, 1, 0, 1)
        v.setSpacing(3)
        self.history = QtWidgets.QPlainTextEdit(readOnly=True)
        self.history.setObjectName("CommandHistory")
        self.history.setMaximumBlockCount(300)
        self.history.setFocusPolicy(Qt.NoFocus)
        mono = QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont)
        mono.setPointSizeF(max(8.5, mono.pointSizeF() - 0.5))
        self.history.setFont(mono)
        self.history.setFixedHeight(int(QtGui.QFontMetrics(mono).lineSpacing() * 6.6) + 6)
        self.history.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.history.hide()  # opened by the ▴ button (and HELP): the 3D view keeps the room
        v.addWidget(self.history)
        row = QtWidgets.QHBoxLayout()
        row.setSpacing(6)
        self.history_btn = QtWidgets.QToolButton(text="▴", checkable=True)
        self.history_btn.setObjectName("CommandHistoryButton")
        self.history_btn.setToolTip("Show the command messages")
        self.history_btn.setCursor(Qt.PointingHandCursor)
        self.history_btn.setAutoRaise(True)
        self.history_btn.toggled.connect(self.show_history)
        self.prompt = QtWidgets.QLabel("Command:")
        self.prompt.setObjectName("CommandPrompt")
        self.prompt.setStyleSheet("font-weight: 600;")
        self.edit = CommandLineEdit()
        self.edit.setFont(mono)
        self.edit.setPlaceholderText("Type a command (HELP lists them) or a point like 10,5 · Ctrl+Space jumps here")
        row.addWidget(self.history_btn)
        row.addWidget(self.prompt)
        row.addWidget(self.edit, 1)
        self.buttons = {}
        for name, key, tip in TOGGLES:
            b = QtWidgets.QToolButton(text=name, checkable=True)
            b.setToolTip(f"{tip} ({key})")
            b.setCursor(Qt.PointingHandCursor)
            b.setStyleSheet("QToolButton { padding: 2px 7px; font-size: 11px; font-weight: 600; }")
            b.toggled.connect(lambda on, n=name: self.toggled.emit(n, on))
            self.buttons[name] = b
            row.addWidget(b)
        v.addLayout(row)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        from . import festive

        festive.follow(self)  # a theme's snow cap stays on the top edge

    def log(self, text):
        self.history.appendPlainText(str(text))
        self.history.verticalScrollBar().setValue(self.history.verticalScrollBar().maximum())
        self.logged.emit(str(text))

    def show_history(self, on: bool = True) -> None:
        """Open (or close) the messages above the command row."""
        on = bool(on)
        if self.history_btn.isChecked() != on:
            self.history_btn.setChecked(on)  # comes back here through toggled
            return
        self.history.setVisible(on)
        self.history_btn.setText("▾" if on else "▴")
        self.history_btn.setToolTip("Hide the command messages" if on else "Show the command messages")
        if on:
            self.history.verticalScrollBar().setValue(self.history.verticalScrollBar().maximum())

    def set_prompt(self, text):
        text = text if text.endswith(":") else text + ":"
        self.prompt.setText(text if len(text) <= 90 else text[:87] + "…:")
        self.prompt.setToolTip(text)

    def set_toggle(self, name, on):
        b = self.buttons[name]
        if b.isChecked() != bool(on):
            b.blockSignals(True)
            b.setChecked(bool(on))
            b.blockSignals(False)


class _TypeToCommandLine(QtCore.QObject):
    """Typing numbers or coordinates over the 3D view goes to the command line, as SketchUp's typed values go to its
    Measurements box. (Space is the Select tool, as in SketchUp; Ctrl+Space jumps to the command line.)"""

    def __init__(self, win):
        super().__init__(win)
        self.win = win

    def eventFilter(self, obj, e):
        if e.type() == QtCore.QEvent.KeyPress and not (e.modifiers() & (Qt.ControlModifier | Qt.AltModifier)):
            if e.text() and (e.text() in TYPE_KEYS or (e.text() in "xX" and getattr(  # x5 after a Ctrl copy
                    self.win, "_array_possible", lambda: False)())):  # (su_keys.py), else X is Text
                self.win.focus_command_line(e.text())
                return True
        return False


class CadTools:
    """Mixed into MainWindow (see the module docstring)."""

    # ------------------------------------------------------------------ state and setup
    def _cad_state(self):
        if hasattr(self, "selected_models"):
            return
        self.selected_models: set = set()
        self.hidden_models: set = set()
        self.osnap_on = True  # always on (the owner, 19 December: no button, key or command turns it off)
        self.osnap_kinds = cad.ALL_SNAPS - {cad.NEAREST}  # running snaps; Nearest catches every click near a wall
        self.ortho_on = False
        self.axis_snap_on = _saved_axis_snap()  # the owner, 18 December: axis snapping on/off (AXIS, F6), remembered
        self._cmd = None  # the running command (a generator) and what it waits for
        self._ask = None
        self._cmd_name = None
        self._last_cmd = None
        self._last_pt = None  # last point picked or typed, for @ relative input
        self._cursor_xy = None
        self._snap_hit = None
        self._snap_cache = None
        self._marker_key = None
        self._grid_step = 0.05
        self._import_queue = []
        self._importing = False

    def _init_cad(self):
        """Build the command bar and the drafting shortcuts (after the rest of the window). The command row sits in the
        status row, after the memory reading and before the status message (one row at the bottom, so the 3D view
        gets the room); a window without that strip has it under the 3D view."""
        self._cad_state()
        self.cmd_bar = CommandBar()
        message = getattr(self, "status_message", None)
        strip = message.parentWidget() if message is not None else None
        in_status = strip is not None and strip.layout() is not None
        if in_status:
            row = strip.layout()
            # typing gets 3/5 of the row up to 900 px, the messages (and the pet beside them) the rest
            self.cmd_bar.setMaximumWidth(900)
            row.insertWidget(row.indexOf(message), self.cmd_bar, 3)
            row.setStretchFactor(message, 2)
        else:
            self._central_layout.addWidget(self.cmd_bar)
        self._central_layout.setStretchFactor(self.plotter.interactor, 1)
        self.cmd_bar.edit.submitted.connect(self._cmd_submit)
        self.cmd_bar.edit.cancelled.connect(lambda: self.cancel_command(back_to_view=True))
        self.cmd_bar.toggled.connect(self._set_toggle)
        for name, key, _tip in TOGGLES:
            act = QtGui.QAction(name, self, shortcut=QtGui.QKeySequence(key))
            act.triggered.connect(lambda _=False, n=name: self._set_toggle(n, not self._toggle_state(n)))
            self.addAction(act)
        self._type_filter = _TypeToCommandLine(self)
        self.plotter.interactor.installEventFilter(self._type_filter)
        self.snap.currentIndexChanged.connect(lambda *_: self._sync_toggles())
        self.show_ground.toggled.connect(lambda *_: self._sync_toggles())
        self._sync_toggles()
        self.cmd_bar.log("Type a command (HELP lists them all) · while drawing, type points like 10,5 or @4,3 "
                         "or a length · F8 ortho, F9 snap")
        if in_status:  # from now on each answer also shows as the status message (the start hint above does not)
            self.cmd_bar.logged.connect(lambda text: self.statusBar().showMessage(text, 8000))
        from .. import _dev_credits

        _dev_credits.install_hidden_shortcut(self)
        self._idle_prompt()

    def focus_command_line(self, text=""):
        self.cmd_bar.edit.setFocus()
        if text:
            self.cmd_bar.edit.insert(text)

    # ---- toggles
    def _toggle_state(self, name) -> bool:
        return {"SNAP": self._snap_step() > 0, "GRID": self.show_ground.isChecked(), "ORTHO": self.ortho_on,
                "AXIS": getattr(self, "axis_snap_on", True)}[name]

    def _set_toggle(self, name, on):
        if name == "SNAP":
            if on and self._snap_step() == 0:
                i = self.snap.findData(self._grid_step)
                if i < 0:
                    i = self.snap.findData(0.05)
                self.snap.setCurrentIndex(i if i >= 0 else 1)
            elif not on and self._snap_step() > 0:
                self._grid_step = self._snap_step()
                self.snap.setCurrentIndex(0)
        elif name == "GRID":
            self.show_ground.setChecked(bool(on))
        elif name == "ORTHO":
            self.ortho_on = bool(on)
        elif name == "AXIS":
            self.axis_snap_on = bool(on)
            try:
                from .store import settings

                settings().setValue("axis_snap", bool(on))  # kept for the next start (POSTTERRA_HOME in tests)
            except Exception:  # noqa: BLE001 (not kept: it still works now)
                pass
            if not on and hasattr(self, "_pp_clear"):
                self._pp_clear()
        self._sync_toggles()
        self.statusBar().showMessage(f"{name} {'on' if self._toggle_state(name) else 'off'}")

    def _sync_toggles(self):
        if hasattr(self, "cmd_bar"):
            for name, _key, _tip in TOGGLES:
                self.cmd_bar.set_toggle(name, self._toggle_state(name))

    # ------------------------------------------------------------------ the command runner
    def _idle_prompt(self):
        self.cmd_bar.set_prompt("Command")

    @property
    def command_running(self) -> bool:
        return self._cmd is not None

    def run_command(self, text) -> bool:
        """Start a command by name or alias (command line, menus, self-test)."""
        text = str(text).strip()
        head_parts = text.split(None, 1)
        if head_parts and head_parts[0].lower() in ("escanim", "escalatoranim"):
            if self.is_presenting:
                return False
            self.cancel_command(quiet=True)
            self._last_cmd = "escanim"
            arg = head_parts[1].strip() if len(head_parts) > 1 else ""
            self.cmd_bar.log("Command: ESCANIM" + (f" {arg}" if arg else ""))
            self._cmd_escanim(arg)
            self._cmd_finished()
            return True
        if head_parts and head_parts[0].lower() in ("tiffstudio", "photoshop"):
            if self.is_presenting:
                return False
            self.cancel_command(quiet=True)
            self._last_cmd = "tiffstudio"
            arg = head_parts[1].strip() if len(head_parts) > 1 else ""
            self.cmd_bar.log("Command: TIFFSTUDIO" + (f" {arg}" if arg else ""))
            self._cmd_tiffstudio(arg)
            self._cmd_finished()
            return True
        if head_parts and head_parts[0].lower() in ("copytex", "sampletex"):
            if self.is_presenting:
                return False
            self.cancel_command(quiet=True)
            self._last_cmd = "copytex"
            arg = head_parts[1].strip() if len(head_parts) > 1 else ""
            self.cmd_bar.log("Command: COPYTEX" + (f" {arg}" if arg else ""))
            self._cmd_copytex(arg)
            self._cmd_finished()
            return True
        if head_parts and head_parts[0].lower() == "pastetex":
            if self.is_presenting:
                return False
            self.cancel_command(quiet=True)
            self._last_cmd = "pastetex"
            arg = head_parts[1].strip() if len(head_parts) > 1 else ""
            self.cmd_bar.log("Command: PASTETEX" + (f" {arg}" if arg else ""))
            self._cmd_pastetex(arg)
            self._cmd_finished()
            return True
        if head_parts and head_parts[0].lower() == "maptex":
            if self.is_presenting:
                return False
            self.cancel_command(quiet=True)
            self._last_cmd = "maptex"
            arg = head_parts[1].strip() if len(head_parts) > 1 else ""
            self.cmd_bar.log("Command: MAPTEX" + (f" {arg}" if arg else ""))
            self._cmd_maptex(arg)
            self._cmd_finished()
            return True
        if head_parts and head_parts[0].lower() in ("dormer", "cupola", "multitier"):
            if self.is_presenting:
                return False
            self.cancel_command(quiet=True)
            cmd_key = head_parts[0].lower()
            self._last_cmd = cmd_key
            arg = head_parts[1].strip() if len(head_parts) > 1 else ""
            self.cmd_bar.log(f"Command: {cmd_key.upper()}" + (f" {arg}" if arg else ""))
            getattr(self, f"_cmd_{cmd_key}")(arg)
            self._cmd_finished()
            return True
        if head_parts and head_parts[0].lower() in ("roofwing", "manualroof"):
            if self.is_presenting:
                return False
            self.cancel_command(quiet=True)
            self._last_cmd = "roofwing"
            arg = head_parts[1].strip() if len(head_parts) > 1 else ""
            self.cmd_bar.log("Command: ROOFWING" + (f" {arg}" if arg else ""))
            self._cmd_roofwing(arg)
            self._cmd_finished()
            return True
        if head_parts and head_parts[0].lower() == "roofextrude":
            if self.is_presenting:
                return False
            self.cancel_command(quiet=True)
            self._last_cmd = "roofextrude"
            arg = head_parts[1].strip() if len(head_parts) > 1 else ""
            self.cmd_bar.log("Command: ROOFEXTRUDE" + (f" {arg}" if arg else ""))
            self._cmd_roofextrude(arg)
            self._cmd_finished()
            return True
        if head_parts and head_parts[0].lower() == "roofsplit":
            if self.is_presenting:
                return False
            self.cancel_command(quiet=True)
            self._last_cmd = "roofsplit"
            arg = head_parts[1].strip() if len(head_parts) > 1 else ""
            self.cmd_bar.log("Command: ROOFSPLIT" + (f" {arg}" if arg else ""))
            self._cmd_roofsplit(arg)
            self._cmd_finished()
            return True
        if head_parts and head_parts[0].lower() in ("manual", "usermanual"):
            if self.is_presenting:
                return False
            self.cancel_command(quiet=True)
            self._last_cmd = "manual"
            arg = head_parts[1].strip() if len(head_parts) > 1 else ""
            self.cmd_bar.log("Command: MANUAL" + (f" {arg}" if arg else ""))
            self._cmd_manual(arg)
            self._cmd_finished()
            return True
        if head_parts and head_parts[0].lower() in ("shortcuts", "keys"):
            if self.is_presenting:
                return False
            self.cancel_command(quiet=True)
            self._last_cmd = "shortcuts"
            arg = head_parts[1].strip() if len(head_parts) > 1 else ""
            self.cmd_bar.log("Command: SHORTCUTS" + (f" {arg}" if arg else ""))
            self._cmd_shortcuts(arg)
            self._cmd_finished()
            return True
        if head_parts and head_parts[0].lower() == "freehand":
            if self.is_presenting:
                return False
            self.cancel_command(quiet=True)
            self._last_cmd = "freehand"
            self.cmd_bar.log("Command: FREEHAND")
            if hasattr(self, "_cmd_freehand"):
                self._cmd_freehand()
            elif "freehand" in getattr(self, "tool_actions", {}):
                self.tool_actions["freehand"].trigger()
            self._cmd_finished()
            return True
        if head_parts and head_parts[0].lower() in ("arc", "arccenter"):
            if self.is_presenting:
                return False
            self.cancel_command(quiet=True)
            self._last_cmd = "arccenter"
            self.cmd_bar.log("Command: ARC")
            if hasattr(self, "_cmd_arc_center"):
                self._cmd_arc_center()
            elif "arc_center" in getattr(self, "tool_actions", {}):
                self.tool_actions["arc_center"].trigger()
            self._cmd_finished()
            return True
        if head_parts and head_parts[0].lower() == "pie":
            if self.is_presenting:
                return False
            self.cancel_command(quiet=True)
            self._last_cmd = "pie"
            self.cmd_bar.log("Command: PIE")
            if hasattr(self, "_cmd_pie"):
                self._cmd_pie()
            elif "pie" in getattr(self, "tool_actions", {}):
                self.tool_actions["pie"].trigger()
            self._cmd_finished()
            return True
        if head_parts and head_parts[0].lower() == "outliner":
            if self.is_presenting:
                return False
            self.cancel_command(quiet=True)
            self._last_cmd = "outliner"
            arg = head_parts[1].strip() if len(head_parts) > 1 else ""
            self.cmd_bar.log("Command: OUTLINER" + (f" {arg}" if arg else ""))
            self._cmd_outliner(arg)
            self._cmd_finished()
            return True
        if head_parts and head_parts[0].lower() == "fog":
            if self.is_presenting:
                return False
            self.cancel_command(quiet=True)
            self._last_cmd = "fog"
            arg = head_parts[1].strip() if len(head_parts) > 1 else ""
            self.cmd_bar.log("Command: FOG" + (f" {arg}" if arg else ""))
            self._cmd_fog(arg)
            self._cmd_finished()
            return True
        if head_parts and head_parts[0].lower() in ("twopoint", "2pp"):
            if self.is_presenting:
                return False
            self.cancel_command(quiet=True)
            self._last_cmd = "twopoint"
            arg = head_parts[1].strip() if len(head_parts) > 1 else ""
            self.cmd_bar.log("Command: TWOPOINT" + (f" {arg}" if arg else ""))
            self._cmd_twopoint(arg)
            self._cmd_finished()
            return True
        if head_parts and head_parts[0].lower() == "hide":
            if self.is_presenting:
                return False
            self.cancel_command(quiet=True)
            self._last_cmd = "hide"
            arg = head_parts[1].strip() if len(head_parts) > 1 else ""
            self.cmd_bar.log("Command: HIDE" + (f" {arg}" if arg else ""))
            self._cmd_hide(arg)
            self._cmd_finished()
            return True
        if head_parts and head_parts[0].lower() == "unhide":
            if self.is_presenting:
                return False
            self.cancel_command(quiet=True)
            self._last_cmd = "unhide"
            arg = head_parts[1].strip() if len(head_parts) > 1 else ""
            self.cmd_bar.log("Command: UNHIDE" + (f" {arg}" if arg else ""))
            self._cmd_unhide(arg)
            self._cmd_finished()
            return True
        if head_parts and head_parts[0].lower() == "unhideall":
            if self.is_presenting:
                return False
            self.cancel_command(quiet=True)
            self._last_cmd = "unhideall"
            arg = head_parts[1].strip() if len(head_parts) > 1 else ""
            self.cmd_bar.log("Command: UNHIDEALL" + (f" {arg}" if arg else ""))
            self._cmd_unhideall(arg)
            self._cmd_finished()
            return True
        if head_parts and head_parts[0].lower() == "tagfolder":
            if self.is_presenting:
                return False
            self.cancel_command(quiet=True)
            self._last_cmd = "tagfolder"
            arg = head_parts[1].strip() if len(head_parts) > 1 else ""
            self.cmd_bar.log("Command: TAGFOLDER" + (f" {arg}" if arg else ""))
            self._cmd_tagfolder(arg)
            self._cmd_finished()
            return True
        if head_parts and head_parts[0].lower() in ("sketchup", "sketchupmode"):
            if self.is_presenting:
                return False
            self.cancel_command(quiet=True)
            self._last_cmd = "sketchup"
            arg = head_parts[1].strip() if len(head_parts) > 1 else ""
            self.cmd_bar.log("Command: SKETCHUP" + (f" {arg}" if arg else ""))
            self._cmd_sketchup(arg)
            self._cmd_finished()
            return True
        if head_parts and head_parts[0].lower() in ("postex", "texpos"):
            if self.is_presenting:
                return False
            self.cancel_command(quiet=True)
            self._last_cmd = "postex"
            self.cmd_bar.log("Command: POSTEX")
            self._cmd_finished()
            if hasattr(self, "begin_texture_position"):
                self.begin_texture_position()
            return True
        if head_parts and head_parts[0].lower() in ("importimg", "placeimg"):
            if self.is_presenting:
                return False
            self.cancel_command(quiet=True)
            self._last_cmd = "importimg"
            arg = head_parts[1].strip().strip('"').strip("'") if len(head_parts) > 1 else ""
            self.cmd_bar.log("Command: IMPORTIMG" + (f" {arg}" if arg else ""))
            self._cmd_finished()
            if hasattr(self, "import_image_on_face"):
                self.import_image_on_face(arg or None)
            return True
        spec = cad.resolve_command(text)
        args = ()
        if spec is None and " " in text:  # "LOCATE Jalan Padungan": a command that takes the rest of the line
            head, rest = text.split(None, 1)
            spec = cad.resolve_command(head)
            if spec is not None and spec.name in cad.TAKES_TEXT:
                args = (rest.strip(),)
            else:
                spec = None
        if spec is None:
            from .. import _dev_credits

            if _dev_credits.is_secret_trigger(text):
                return _dev_credits.open_developer_credits(self)
            if head_parts and hasattr(self, "_em_run_plugin_command"):
                if self.is_presenting:
                    return False
                cmd_key = head_parts[0].strip()
                cmd_arg = head_parts[1].strip() if len(head_parts) > 1 else ""
                has_cmd = (
                    self._em_has_plugin_command(cmd_key)
                    if hasattr(self, "_em_has_plugin_command")
                    else True
                )
                if has_cmd:
                    self.cancel_command(quiet=True)
                    self._last_cmd = cmd_key.lower()
                    self.cmd_bar.log(f"Command: {cmd_key.upper()}" + (f" {cmd_arg}" if cmd_arg else ""))
                    if self._em_run_plugin_command(cmd_key, cmd_arg):
                        self._cmd_finished()
                        return True
            self.cmd_bar.log(f'Unknown command "{text}". Type HELP for the list.')
            return False
        if self.is_presenting:
            return False
        self.cancel_command(quiet=True)
        self._last_cmd = spec.name
        self.cmd_bar.log(f"Command: {spec.title.upper()}" + (f" {args[0]}" if args else ""))
        result = getattr(self, f"_cmd_{spec.name}")(*args)
        if inspect.isgenerator(result):
            self._cmd, self._cmd_name = result, spec.title
            self._cmd_step(None, first=True)
        else:
            self._cmd_finished()
        return True

    def _cmd_step(self, value, first=False):
        try:
            ask = next(self._cmd) if first else self._cmd.send(value)
        except StopIteration:
            return self._cmd_finished()
        except (CadInputError, ValueError) as e:
            self.cmd_bar.log(str(e))
            return self._cmd_finished()
        self._ask = ask
        self.cmd_bar.set_prompt(ask.full_prompt())
        self._hint(f"{self._cmd_name}: {ask.full_prompt()} · Esc stops")
        if ask.kind in ("number", "angle", "choice"):
            self.focus_command_line()
        elif self.cmd_bar.edit.hasFocus():
            self.plotter.interactor.setFocus()

    def _cmd_finished(self):
        self._cmd = self._ask = None
        self._cmd_name = None
        self._clear_cmd_preview()
        self._idle_prompt()
        self._hint(self.click_mode)
        if self.cmd_bar.edit.hasFocus():
            self.plotter.interactor.setFocus()

    def cancel_command(self, quiet=False, back_to_view=False):
        if self._cmd is not None:
            self._cmd.close()
            if not quiet:
                self.cmd_bar.log("*Cancelled*")
            self._cmd_finished()
        elif back_to_view:
            self.plotter.interactor.setFocus()

    def _cmd_submit(self, text):
        text = text.strip()
        self.cmd_bar.edit.clear()
        if self._cmd is None:
            if hasattr(self, "_cut_typed") and self._cut_typed(text):  # a Cut's size or depth; Enter closes a curve
                return
            if hasattr(self, "_roof_typed") and self._roof_typed(text):  # a roof's pitch (30°) or ridge height
                return
            if hasattr(self, "_room_typed") and self._room_typed(text):  # a room's size, a wall pull's distance
                return
            if hasattr(self, "_grip_typed") and self._grip_typed(text):  # a Scale grip's 2, 2,1,1 or 9m
                return
            if hasattr(self, "_photo_typed") and self._photo_typed(text):  # a ground photo's exact width or W,H
                return
            if hasattr(self, "is_placing_image") and self.is_placing_image() and hasattr(self, "_imgplace_typed") and self._imgplace_typed(text):
                return
            if not text:
                if hasattr(self, "_ext_finish") and self._ext_finish():  # ends a Pipe / Copy Along Path path
                    return
                if self.click_mode == "freehand" and hasattr(self, "_su_draw_finish") and self._su_draw_finish():
                    return
                if self._last_cmd:
                    self.run_command(self._last_cmd)
                return
            if getattr(self, "_face_draw", None) is not None and self._face_typed(text):
                return  # the size of a rectangle on a face, or an Offset distance
            if hasattr(self, "_su_typed") and self._su_typed(text):  # Follow Me size, eye height, guides ...
                return
            if hasattr(self, "_su_draw_typed") and self._su_draw_typed(text):  # Freehand, Arc, Pie radius/angle/24s
                return
            if hasattr(self, "_su_keys_typed") and self._su_keys_typed(text):  # 24s, 5r, 10m, Zoom's field of view
                return
            if self._typed_after_drag(text):  # a number right after a drag makes it exact
                return
            drawing = self._draw_pts or getattr(self, "_circle_center", None) is not None
            if self.click_mode in ("rect", "poly", "tape", "circle", "ngon") and (text[0] in TYPE_KEYS or drawing):
                return self._tool_typed(text)
            self.run_command(text)
            return
        ask = self._ask
        self.cmd_bar.log(f"{ask.full_prompt()}: {text}")
        try:
            value = self._parse_answer(ask, text)
        except CadInputError as e:
            self.cmd_bar.log(str(e))
            return
        if ask.kind in ("point", "points") and value is not None:
            self._last_pt = tuple(float(c) for c in value)
        self._cmd_step(value)

    def _parse_answer(self, ask, text):
        if not text:
            if ask.default is not None:
                return ask.default
            if ask.optional or ask.kind in ("select", "points"):
                return None
            raise CadInputError("Type a value, or press Esc to stop")
        if ask.kind in ("point", "points"):
            return self._typed_point(text, ask.base)
        if ask.kind == "number":
            if ask.unit == "count":
                n = cad.parse_length(text)
                if n < 1 or abs(n - round(n)) > 1e-9:
                    raise CadInputError("Type a whole number like 3")
                return int(round(n))
            n = cad.parse_length(text)
            if ask.unit == "factor" and n <= 0:
                raise CadInputError("The scale factor must be more than 0, like 2 or 0.5")
            return n
        if ask.kind == "angle":
            return cad.parse_angle(text)
        if ask.kind == "choice":
            t = text.lower()
            for key, label in ask.options:
                if t == key.lower() or label.lower().startswith(t):
                    return key
            raise CadInputError("Type one of: " + ", ".join(label for _k, label in ask.options))
        if ask.kind == "select":
            if text.lower() in ("all", "a"):
                self._select_everything()
                return None
            raise CadInputError("Click objects, type ALL, or press Enter when done")
        raise CadInputError("Click in the view")

    def _typed_point(self, text, base=None):
        """A typed point: x,y / @dx,dy / @d<a / d<a, or a bare length in the direction of the mouse from *base*."""
        z0 = float(base[2]) if base is not None and len(base) > 2 else self.project.ground_z()
        if base is not None and not any(c in text for c in ",<@"):
            length = cad.parse_length(text)
            b2 = np.asarray(base, float)[:2]
            toward = self._cursor_xy if self._cursor_xy is not None else (b2[0] + 1.0, b2[1])
            infer_lock = getattr(self, "_infer_lock", None) if getattr(self, "inference_on", True) else None
            if infer_lock is not None and not self.ortho_on:
                u = np.asarray(infer_lock.direction, float)[:2]
                un = float(np.linalg.norm(u))
                if un > 1e-9 and np.all(np.isfinite(u)):
                    u = u / un
                    t = float(np.dot(np.asarray(toward, float)[:2] - b2, u))
                    sign = -1.0 if t < -1e-9 else 1.0
                    toward = (float(b2[0] + sign * u[0]), float(b2[1] + sign * u[1]))
            x, y = cad.direction_point(b2, toward, length)
            if self.ortho_on:
                x, y = self._ortho_xy(b2, (x, y))
                x, y = cad.direction_point(b2, (x, y), length)
            return np.array([x, y, z0])
        last = self._last_pt if self._last_pt is not None else (tuple(base) if base is not None else None)
        x, y, z = cad.parse_point(text, last=last)
        return np.array([x, y, z0 if z is None else z])

    # ---- clicks and mouse moves from the 3D view
    def _cad_click(self, x, y, ctrl=False) -> bool:
        """A click while a command runs answers it. Returns True when the click was used."""
        ask = self._ask
        if ask is None:
            return False
        if ask.kind in ("point", "points", "angle"):
            p = self._cad_point_at(x, y, ask.base)
            if p is None:
                return True
            if ask.kind == "angle":
                if ask.base is None or np.allclose(p[:2], ask.base[:2]):
                    return True
                value = math.degrees(math.atan2(p[1] - ask.base[1], p[0] - ask.base[0]))
                self.cmd_bar.log(f"{ask.full_prompt()}: {value:.2f}°")
            else:
                value = p
                self._last_pt = tuple(float(c) for c in p)
                self.cmd_bar.log(f"{ask.full_prompt()}: {cad.format_point(p)}")
            self._cmd_step(value)
            return True
        if ask.kind == "select":
            hit = self._model_hit(x, y)
            if hit is not None and hit.get("mid") is not None:
                self._select_model(hit["mid"], toggle=True)
            elif hit is not None and hit.get("bid") is not None:
                self._select_building(hit["bid"], toggle=True)
            n = len(self._selected_building_ids()) + len(self.selected_models)
            self.cmd_bar.set_prompt(f"{ask.full_prompt()} ({n} selected)")
            return True
        self.cmd_bar.log("Type the value in the command line (or press Esc)")
        return True

    def _cad_mouse_move(self, x, y):
        """Snap marker, smart inference guides and the command's rubber band follow the mouse."""
        drawing = self.click_mode in ("rect", "poly", "circle", "ngon", "shape")
        ask = self._ask
        wants_point = ask is not None and ask.kind in ("point", "points", "angle")
        if not (drawing or wants_point):
            changed = False
            actors = self.plotter.actors
            if (self._marker_key is not None
                    or "osnap_marker" in actors
                    or "osnap_label-labels" in actors):
                self._clear_marker()
                changed = True
            if ((getattr(self, "_axis_key", None) is not None
                 or "axis_guide" in actors
                 or "axis_label-labels" in actors)
                    and hasattr(self, "_clear_axis_guide")):
                self._clear_axis_guide()
                changed = True
            if ((getattr(self, "_infer_render_key", None) is not None
                 or "infer_label-labels" in actors)
                    and hasattr(self, "_infer_clear")):
                self._infer_clear(render=False)
                changed = True
            if changed:
                self.plotter.render()
            return
        g = self._ground_point(x, y)
        if g is None:
            return
        self._cursor_xy = np.asarray(g[:2], float)
        if wants_point:
            base = ask.base
        elif self.click_mode in ("circle", "ngon"):
            c = getattr(self, "_circle_center", None)
            base = None if c is None else np.array([*c, g[2]])
        else:
            base = np.array([*self._draw_pts[-1], g[2]]) if self._draw_pts else None
        xy, snap = self._cad_xy(g[:2], base, (x, y))
        self._cursor_xy = np.asarray(xy[:2], float)
        infer_res = getattr(self, "_infer_result", None) if getattr(self, "inference_on", True) else None
        z_surf = self._ground_overlay_z(g[2], 0.0) if hasattr(self, "_ground_overlay_z") else float(g[2])
        if infer_res is not None and hasattr(self, "_infer_render"):
            changed = False
            if self._marker_key is not None:
                self._clear_marker()
                changed = True
            if getattr(self, "_axis_key", None) is not None:
                self._axis_key = None
                for name in ("axis_guide", "axis_label", "axis_label-labels"):
                    self.plotter.remove_actor(name, render=False)
                changed = True
            changed = self._infer_render(infer_res, z_surf, (x, y)) or changed
        else:
            changed = False
            if hasattr(self, "_infer_render"):
                changed = self._infer_render(None, z_surf, (x, y)) or changed
            changed = self._show_marker(snap, z_surf, (x, y)) or changed
            changed = self._show_axis_guide(base, xy, z_surf) or changed
        if wants_point and ask.base is not None:
            b = np.asarray(ask.base, float)
            a = np.array([xy[0], xy[1], b[2]])
            z_line = self._ground_overlay_z(b[2], 0.002) if hasattr(self, "_ground_overlay_z") else float(b[2]) + 0.002
            b_draw = np.array([b[0], b[1], z_line], float)
            a_draw = np.array([a[0], a[1], z_line], float)
            lines = [np.vstack([b_draw, a_draw])]
            label = cad.format_length(float(np.linalg.norm(a[:2] - b[:2])))
            if ask.kind == "angle":
                label = f"{math.degrees(math.atan2(a[1] - b[1], a[0] - b[0])):.1f}°"
            self._show_cmd_preview(lines, (a_draw + b_draw) / 2, label)
        elif changed:
            self.plotter.render()

    def _cad_point_at(self, x, y, base=None):
        g = self._ground_point(x, y)
        if g is None:
            return None
        xy, _snap = self._cad_xy(g[:2], base, (x, y))
        return np.array([xy[0], xy[1], g[2]])

    def _cad_xy(self, xy, base=None, screen=None):
        """Where a click at ground point *xy* really goes: smart inference / object snap, else grid snap & Ortho."""
        snap = None
        self._axis_hit = None
        self._poly_closing = False
        lock = self._axis_lock_now(base) if base is not None and hasattr(self, "_axis_lock_now") else None
        near = self._pull_near(screen) if base is not None else None
        infer_res = None
        is_rect_far = base is not None and getattr(self, "click_mode", None) == "rect" and not self.command_running

        close_pt = self._poly_close_hit(xy, screen) if hasattr(self, "_poly_close_hit") else None
        if close_pt is not None and lock is not None and base is not None:
            on_lock = np.asarray(self._on_axis_line(base, close_pt, lock), float)[:2]
            if float(np.linalg.norm(on_lock - close_pt)) > 1e-3:
                close_pt = None
        if close_pt is not None:
            infer_lock = getattr(self, "_infer_lock", None)
            if infer_lock is not None and not self.ortho_on and lock is None:
                lo = np.asarray(infer_lock.origin, float)[:2]
                ld = np.asarray(infer_lock.direction, float)[:2]
                proj_p = lo + ld * float(np.dot(close_pt - lo, ld))
                if float(np.linalg.norm(proj_p - close_pt)) > 1e-3:
                    close_pt = None
        if close_pt is not None:
            self._poly_closing = True
            pt = (float(close_pt[0]), float(close_pt[1]))
            out = np.array(pt, float)
            snap = cad.Snap(kind=cad.ENDPOINT, point=pt)
            if getattr(self, "inference_on", True) and hasattr(self, "_infer_result"):
                from .. import inference as inf

                guides = ()
                if base is not None:
                    b2 = np.asarray(base, float)[:2]
                    d = out - b2
                    dist = float(np.linalg.norm(d))
                    if dist > 1e-6:
                        u_dir = d / dist
                        tol_sin = math.sin(math.radians(inf.INFER_TOL_DEG))
                        ang = self._infer_axes_angle() if hasattr(self, "_infer_axes_angle") else 0.0
                        rad = math.radians(ang)
                        ux = np.array([math.cos(rad), math.sin(rad)], float)
                        uy = np.array([-math.sin(rad), math.cos(rad)], float)
                        if abs(float(u_dir[0] * ux[1] - u_dir[1] * ux[0])) <= tol_sin:
                            guides = (inf.InferenceGuide("axis_x", (float(b2[0]), float(b2[1])), pt, inf.INFER_COLORS["axis_x"]),)
                        elif abs(float(u_dir[0] * uy[1] - u_dir[1] * uy[0])) <= tol_sin:
                            guides = (inf.InferenceGuide("axis_y", (float(b2[0]), float(b2[1])), pt, inf.INFER_COLORS["axis_y"]),)
                        elif len(getattr(self, "_draw_pts", ())) >= 2:
                            prev_vec = np.asarray(self._draw_pts[-1], float)[:2] - np.asarray(self._draw_pts[-2], float)[:2]
                            plen = float(np.linalg.norm(prev_vec))
                            if plen > 1e-6:
                                p_unit = prev_vec / plen
                                if abs(float(np.dot(u_dir, p_unit))) <= tol_sin:
                                    guides = (inf.InferenceGuide("perpendicular", (float(b2[0]), float(b2[1])), pt, inf.INFER_COLORS["perpendicular"]),)
                self._infer_result = inf.InferenceResult(
                    point=pt,
                    kind="end",
                    label="Start Point · Close",
                    color=inf.INFER_COLORS["end"],
                    guides=guides,
                )
            elif hasattr(self, "_infer_result"):
                self._infer_result = None
            self._snap_hit = snap
            return out, snap

        if getattr(self, "inference_on", True) and hasattr(self, "_infer_resolve_ground"):
            prev_dir = None
            if (
                not self.command_running
                and getattr(self, "click_mode", None) == "poly"
                and len(getattr(self, "_draw_pts", ())) >= 2
            ):
                prev_dir = np.asarray(self._draw_pts[-1], float) - np.asarray(self._draw_pts[-2], float)
            if lock is not None and hasattr(self, "_infer_lock"):
                self._infer_lock = None
            infer_res = self._infer_resolve_ground(
                xy,
                base=base,
                screen=screen,
                allow_axis=(not is_rect_far and not self.ortho_on and lock is None),
                allow_parallel=(not is_rect_far and not self.ortho_on and lock is None),
                allow_from_point=(lock is None and (not self.ortho_on or base is None)),
                allow_perp=(lock is None and not self.ortho_on),
                allow_lock=(lock is None and not self.ortho_on),
                allow_on_edge=(not self.ortho_on or base is None),
                prev_dir=prev_dir,
                near=near,
            )
            if infer_res is not None:
                _cad_kind = {
                    "end": cad.ENDPOINT,
                    "mid": cad.MIDPOINT,
                    "cen": cad.CENTER,
                    "int": cad.INTERSECTION,
                    "perp": cad.PERPENDICULAR,
                    "on_edge": cad.NEAREST,
                }.get(infer_res.kind)
                if _cad_kind is not None:
                    snap = cad.Snap(kind=_cad_kind, point=infer_res.point)
                if infer_res.kind == "axis_x":
                    self._axis_hit = "x"
                elif infer_res.kind == "axis_y":
                    self._axis_hit = "y"
                if self._axis_hit is not None and base is not None:  # _along_axis holds it at the edge: no flicker
                    self._axis_held = (np.asarray(base, float)[:2], self._axis_hit, self._pull_axes(base)[0][0])
                out = np.array(infer_res.point, float)
            elif base is not None and self.ortho_on:
                out = np.asarray(self._snap_xy(xy), float)
                out = np.array(self._ortho_xy(base, out), float)
            elif base is not None and not is_rect_far:
                out = self._along_axis(xy, base, near)
            else:
                out = np.asarray(self._snap_xy(xy), float)
        else:
            if hasattr(self, "_infer_result"):
                self._infer_result = None
            if self.osnap_on:
                segs, centers = self._snap_geometry()
                if len(segs) or len(centers):
                    snap = cad.find_snap(tuple(xy[:2]), segs, centers, tolerance=self._pick_tolerance(screen),
                                         kinds=self.osnap_kinds,
                                         base=None if base is None else tuple(np.asarray(base, float)[:2]))
            if snap is not None:
                out = np.array(snap.point, float)
            elif base is not None and self.ortho_on:
                out = np.asarray(self._snap_xy(xy), float)
                out = np.array(self._ortho_xy(base, out), float)  # along X or Y (turned axes: ui/rectaxes.py)
            elif base is not None and not is_rect_far:
                out = self._along_axis(xy, base, near)  # SketchUp-style: nearly along X or Y snaps onto that axis
                # (never a Rectangle's far corner from its first: its diagonal is not meant to be on an axis, and a thin
                # strip drawn out along X first would be flattened into a line)
            else:
                out = np.asarray(self._snap_xy(xy), float)

        if lock is not None:  # SketchUp's arrow keys: the point stays on the red or green line from the last one
            out = np.array(self._on_axis_line(base, out, lock), float)  # turned axes: ui/rectaxes.py
            self._axis_hit = lock
            if hasattr(self, "_infer_result"):
                self._infer_result = None
        elif snap is None and infer_res is None and getattr(self, "guides", None):  # On Guide: near a Tape Measure guide
            out = np.asarray(self._on_guide(out, self._pick_tolerance(screen)), float)
        if snap is None and lock is None and getattr(self, "_infer_result", None) is None and not (
                self.ortho_on and base is not None):
            dot = self._shown_dot(screen)
            if dot is not None:
                out, self._axis_hit = dot, None
        self._snap_hit = snap
        return out, snap

    def _shown_dot(self, screen):
        """Where the dot on an edge, corner or middle near the ground is (ui/pinpoint_tools.py), or None. A click goes
        exactly there: worked out on the ground alone, the foot of a building standing a little above the ground was
        missed by as much, and the new shape stood a gap away from its wall."""
        if screen is None or not hasattr(self, "pinpoint_pick_3d") or self._in_plan(*screen):
            return None
        hit = self.pinpoint_pick_3d(*screen, allow_face=False, show=False)
        if hit is None or hit.kind not in ("endpoint", "midpoint", "intersection", "center", "on_edge"):
            return None
        p = np.asarray(hit.point, float)
        if abs(p[2] - self._ground_surface_z()) > NEAR_GROUND:
            return None
        wall = self._model_hit(*screen)
        if wall is not None:  # an edge on the far side of what the mouse is on: not shown, not meant
            o, d = (np.asarray(a, float) for a in self._display_ray(*screen))
            d = d / np.linalg.norm(d)
            if float((p - o) @ d) > float((np.asarray(wall["pos"], float) - o) @ d) + 0.5:
                return None
        return p[:2].copy()

    def _ortho_xy(self, base, xy):
        """Ortho: *xy* on the X or Y line through *base*, whichever is nearer (turned drawing axes: ui/rectaxes.py)."""
        if hasattr(self, "axes_turned") and self.axes_turned():
            return self._turned_ortho(base, xy)
        return cad.ortho(tuple(np.asarray(base, float)[:2]), tuple(np.asarray(xy, float)[:2]))

    def _on_axis_line(self, base, xy, axis):
        """An arrow key's lock: *xy* on the X ("x") or Y ("y") line through *base* (turned axes: ui/rectaxes.py)."""
        if hasattr(self, "axes_turned") and self.axes_turned():
            return self._turned_axis_line(base, xy, axis)
        b, p = np.asarray(base, float)[:2], np.asarray(xy, float)[:2]
        return (p[0], b[1]) if axis == "x" else (b[0], p[1])

    def _pull_near(self, screen):
        """How near a line the mouse at *screen* must be to be pulled onto it: near(the line's direction, metres from
        it, px=PULL_PX) -> bool; None (no place on the screen): only the angle counts. The angle alone held a long line
        from ever further away. With a grid step on it is at least three quarters of a step, so that a side drawn
        nearly straight does not flip to the next grid line."""
        if screen is None:
            return None
        x, y = screen
        g = [self._ground_point(*p) for p in ((x, y), (x + 4, y), (x, y + 4))]
        if any(p is None for p in g):
            return None
        a, b, c = (np.asarray(p, float)[:2] for p in g)
        m = np.column_stack([b - a, c - a]) / 4.0  # metres on the ground a pixel to the side and a pixel down
        if hasattr(self, "_guide_px"):
            m = m * self._guide_px()  # (Windows' scaling)
        det = abs(float(np.linalg.det(m)))
        if not det > 1e-12:
            return None
        to_px, step = np.linalg.inv(m), 0.75 * self._snap_step()

        def near(u, off, px=PULL_PX):
            a_px = det * float(np.linalg.norm(to_px @ np.asarray(u, float)[:2]))  # metres a pixel square to the line
            return off <= max(px * a_px, px / PULL_PX * step)
        return near

    def _along_axis(self, xy, base, near=None) -> np.ndarray:
        """The next point from *base* with the mouse at *xy*: straight along X or Y when the hand is nearly so, else
        on the snap grid. The lock is judged where the hand is, before the grid (rounded first, a side drawn nearly
        straight flipped between straight and a whole 0.5 m step off), and it holds until the hand is a good deal
        further off (at its edge the smallest wobble flipped it on and off). *near*: _pull_near. On a ground photo the
        axes are those of the building on it (ui/map_axes_part.py). AXIS (F6) off: never pulled straight, only on the
        snap grid."""
        b, raw = np.asarray(base, float)[:2], np.asarray(xy, float)[:2]
        axis = None
        if getattr(self, "axis_snap_on", True):
            for angle, origin, deg in self._pull_axes(b):
                out, axis = self._on_near_axis(raw, b, angle, origin, deg, near)
                if axis is not None:
                    break
        self._axis_hit = axis
        self._axis_held = (b, axis, angle) if axis else None
        return np.asarray(self._snap_xy(raw) if axis is None else out, float)

    def _pull_axes(self, b) -> list:
        """The axes that pull a line from *b*: [(the angle they are turned by, where the grid steps on them start, from
        how many degrees they pull)]."""
        usual = cad.AXIS_LOCK_DEG
        if hasattr(self, "axes_turned") and self.axes_turned():  # turned drawing axes (ui/rectaxes.py)
            return [(*self.draw_axes(), usual)]
        angle = self._infer_axes_angle() if hasattr(self, "_infer_axes_angle") else 0.0
        if abs(angle) < 1e-9:
            return [(0.0, (0.0, 0.0), usual)]
        # along the building on the map; north and east too, but the nearer they are to that the closer the mouse must
        # come to them, or the line was pulled two ways at once and hardly free between them
        left = min(usual, (abs(rd.fold90(angle)) - usual) / 2.0)
        return [(angle, b, usual)] + ([(0.0, (0.0, 0.0), left)] if left > 0.0 else [])

    def _on_near_axis(self, raw, b, angle, origin, deg, near) -> tuple:
        """(the point, "x" / "y") on the red or green axis from *b* (the axes turned by *angle*) when the mouse at *raw*
        is near it (within *deg* degrees, and *near*), else (None, None)."""
        bl, rl = rd.to_axes(b, angle, origin), rd.to_axes(raw, angle, origin)
        held = getattr(self, "_axis_held", None)
        held = held[1] if held is not None and np.allclose(held[0], b) and abs(held[2] - angle) < 1e-9 else None
        for within, px in ((2 * deg, HOLD_PX), (deg, PULL_PX)):
            _p, axis = cad.axis_lock(tuple(bl), tuple(rl), tolerance_deg=within)
            if axis is None or (px == HOLD_PX and axis != held):
                continue
            i = "xy".index(axis)
            if near is not None and not near(rd.axis_dirs(angle)[i], abs(float(rl[1 - i] - bl[1 - i])), px):
                continue
            step, on = self._snap_step(), np.array(bl, float)
            on[i] = round(rl[i] / step) * step if step else rl[i]
            return rd.from_axes(on, angle, origin), axis
        return None, None

    def _pick_tolerance(self, screen, pixels=10) -> float:
        if screen is None:
            return 0.5
        a, b = self._ground_point(*screen), self._ground_point(screen[0] + pixels, screen[1])
        if a is None or b is None:
            return 0.5
        return float(max(0.02, np.linalg.norm(np.asarray(b[:2]) - np.asarray(a[:2]))))

    def _snap_geometry(self):
        """Edges and centres that object snap looks at: building footprints and model outlines (cached)."""
        if self._snap_cache is None:
            segs, centers = [], []
            hidden_b, hidden_m = self._hidden_now()
            for b in self.project.buildings:
                if b.id in hidden_b:
                    continue
                segs += cad.polygon_segments(b.polygon)
                c = b.polygon.centroid
                centers.append((c.x, c.y))
            is_ground = getattr(self, "_is_ground_model", None)
            for m in getattr(self.project, "models", []):
                if m.id in hidden_m or (callable(is_ground) and is_ground(m)):
                    continue
                edges, centre = self._model_plan_snap(m)
                segs += edges
                centers.append(centre)
            if getattr(self, "guides", None) or getattr(self, "guide_points", None):  # Tape Measure guides
                gs, gc = self._guide_snap_geometry()
                segs += gs
                centers += gc
            self._snap_cache = (cad._segment_array(segs), centers)  # as one array: not converted on each move
        return self._snap_cache

    def _model_plan_snap(self, m) -> tuple:
        """(edges, centre) of a model for drawing on the ground: the edges of its foot, or of a flat face
        (model_snap.py). The box round it has corners where the shape has none. Kept for each model until its shape
        or place changes."""
        from .. import model_snap

        kept = self.__dict__.setdefault("_model_plan_kept", {})
        parts = tuple(p.vertices for p in m.parts)
        key = (tuple(id(v) for v in parts), m.matrix.tobytes())
        old = kept.get(m.id)
        if old is not None and old[0] == key:
            return old[2]
        try:
            got = (model_snap.plan_edges(m), model_snap.plan_centre(m))
        except Exception:  # noqa: BLE001 (a broken mesh: nothing of it to catch but its middle)
            lo, hi = m.bounds()
            got = ([], ((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2))
        if len(kept) > 2 * len(self.project.models) + 50:  # models long gone
            kept.clear()
        kept[m.id] = (key, parts, got)  # (the points are held, so the ids in the key stay theirs)
        return got

    def _cad_model_changed(self):
        """render_model() calls this: snapping must look at the new shapes."""
        self._snap_cache = None
        if hasattr(self, "cmd_bar"):
            self._render_model_highlight()

    def _hidden_now(self):
        hb, hm = set(self.hidden_ids), set(getattr(self, "hidden_models", set()))
        if hasattr(self.project, "hidden_items"):
            lb, lm = self.project.hidden_items()
            hb |= set(lb)
            hm |= set(lm)
        if hasattr(self, "edit_hidden_context"):
            eb, em = self.edit_hidden_context()
            hb |= set(eb)
            hm |= set(em)
        return hb, hm

    def _show_marker(self, snap, z, screen) -> bool:
        closing = bool(getattr(self, "_poly_closing", False))
        label = None if snap is None else ("Start Point · Close" if closing else cad.SNAP_LABELS.get(snap.kind, snap.kind))
        key = None if snap is None else (snap.kind, round(snap.point[0], 4), round(snap.point[1], 4), label)
        if key == self._marker_key:
            return False
        self._marker_key = key
        self.plotter.remove_actor("osnap_marker", render=False)
        self.plotter.remove_actor("osnap_label", render=False)
        if "osnap_label-labels" in self.plotter.actors:
            self.plotter.remove_actor("osnap_label-labels", render=False)
        if snap is not None:
            s = self._pick_tolerance(screen, 7)
            colour = "#22c55e" if closing else SNAP_COLOUR
            actor = self.plotter.add_mesh(_lines(_marker(snap.kind, *snap.point, z + 0.003, s)), color=colour,
                                          line_width=3, pickable=False, name="osnap_marker", reset_camera=False,
                                          lighting=False, render=False)
            if hasattr(self, "_pull_line_in_front"):
                self._pull_line_in_front(actor)
            self.plotter.add_point_labels(np.array([[snap.point[0], snap.point[1], z + 0.003]]),
                                          [label], name="osnap_label",
                                          font_size=11, text_color="white", shape_color=colour,
                                          shape_opacity=0.9, show_points=False, always_visible=True,
                                          reset_camera=False, render=False)
            sounds = getattr(self, "sounds", None)
            if sounds is not None:
                sounds.play("tick")
        return True

    def _clear_marker(self):
        self._marker_key = None
        self.plotter.remove_actor("osnap_marker", render=False)
        self.plotter.remove_actor("osnap_label", render=False)
        if "osnap_label-labels" in self.plotter.actors:
            self.plotter.remove_actor("osnap_label-labels", render=False)

    def _show_cmd_preview(self, lines, label_at, label):
        actor = self.plotter.add_mesh(_lines(lines), color="#00e5ff", line_width=3, pickable=False, name="cmd_preview",
                                      reset_camera=False, lighting=False)
        if hasattr(self, "_pull_line_in_front"):
            self._pull_line_in_front(actor)
        self.plotter.add_point_labels(np.asarray([label_at], float), [label], name="cmd_preview_label",
                                      font_size=13, text_color="white", shape_color="#00718a", shape_opacity=0.85,
                                      show_points=False, always_visible=True, reset_camera=False)
        self.plotter.render()

    def _clear_cmd_preview(self):
        self._clear_marker()
        if hasattr(self, "_infer_clear"):
            self._infer_lock = None
            self._infer_result = None
            self._infer_clear(render=False)
        for name in ("cmd_preview", "cmd_preview_label", "cmd_area"):
            self.plotter.remove_actor(name, render=False)
        self.plotter.render()

    # ---- typing points while the Rectangle / Polygon / Measure tools draw
    def _tool_typed(self, text):
        mode = self.click_mode
        base = None
        if mode in ("rect", "poly") and self._draw_pts:
            base = np.array([*self._draw_pts[-1], self.project.ground_z()])
        elif mode == "tape" and self._tape_start is not None:
            base = np.asarray(self._tape_start, float)
        word = text.strip().lower()
        if mode == "poly" and self._draw_pts and word in ("a", "arc", "l", "line"):  # as in AutoCAD's PLINE
            self._poly_arc = word in ("a", "arc")
            self._poly_hint()
            self.cmd_bar.log("Polygon: the next sides are curved (L for straight)" if self._poly_arc
                             else "Polygon: the next sides are straight (A for curved)")
            return True
        if mode == "rect" and self._draw_pts and hasattr(self, "_rect_typed_size"):
            done = self._rect_typed_size(text)  # "20,40": the width and height, as SketchUp (ui/freerect.py)
            if done is not None:
                return done
        if base is not None:  # "@" counts from the last point, clicked or typed (a clicked corner set no _last_pt)
            self._last_pt = tuple(float(c) for c in base)
        self.cmd_bar.log(f"{dict(rect='Rectangle', poly='Polygon', tape='Measure', circle='Circle', ngon='Polygon')[mode]}: {text}")
        if mode in ("circle", "ngon") and self._circle_center is not None and not any(c in text for c in ",<@"):
            try:  # a bare number after the centre is the radius
                return self._circle_radius(cad.parse_length(text))
            except CadInputError as e:
                self.cmd_bar.log(str(e))
                return False
        p = None
        if mode == "tape" and base is not None and not any(c in text for c in ",<@") and hasattr(self, "_tape_toward"):
            p = self._tape_toward(base, text)  # up the blue axis too, not only across the ground
        try:
            p = self._typed_point(text, base) if p is None else p
        except CadInputError as e:
            self.cmd_bar.log(str(e))
            return False
        self._last_pt = tuple(float(c) for c in p)
        if mode == "rect":
            return self._rect_xy(p[:2])
        if mode == "poly":
            return self._poly_xy(p[:2])
        if mode in ("circle", "ngon"):
            return self._circle_xy(p[:2])
        return self._tape_at(p)

    # ------------------------------------------------------------------ selection of buildings and models
    def _selection(self):
        return list(self._selected_building_ids()), sorted(self.selected_models)

    def _has_selection(self) -> bool:
        return bool(self._selected_building_ids() or self.selected_models)

    def _select_model(self, mid, toggle=False):
        group_target = getattr(self, "_group_target", None)
        gid = group_target("model", mid) if group_target is not None and self.project.groups else None
        if gid is not None:  # a model in a group: the whole group
            return self.select_group(gid, toggle)
        if toggle:
            self.selected_models ^= {mid}
        else:
            self.bld_list.clearSelection()
            self.selected_models = {mid}
        self._model_selection_changed()
        m = self.project.model(mid)
        if m is not None and mid in self.selected_models:
            self.statusBar().showMessage(f"Selected model '{m.name}' · Ctrl+click adds more")

    def _clear_model_selection(self):
        if self.selected_models:
            self.selected_models = set()
            self._model_selection_changed()

    def _model_selection_changed(self):
        self.selected_models &= {m.id for m in getattr(self.project, "models", [])}
        self._render_model_highlight()
        self._roof_dots_draw()  # (none while a model is selected too: ui/roofdots.py)
        self._sync_model_box()
        if not getattr(self, "_tree_busy", False):
            self._tree_timer.start()
        self._update_edit_actions()

    def _select_everything(self):
        hb, hm = self._hidden_now()
        for i in range(self.bld_list.count()):
            item = self.bld_list.item(i)
            item.setSelected(item.data(Qt.UserRole) not in hb)
        self.selected_models = {m.id for m in self.project.models if m.id not in hm}
        self._model_selection_changed()

    def _render_model_highlight(self):
        from .. import khubaib as kb

        self.plotter.remove_actor("model_highlight", render=False)
        boxes = []
        outfit = self._outfit() if hasattr(self, "_outfit") else ""
        for mid in sorted(self.selected_models):
            m = self.project.model(mid)
            if m is not None and mid not in self.hidden_models:
                if line_erase.is_drawn_face(m):  # a flat shape: its own sides, not a box round it (it looks thick)
                    for _m, e in self._model_edges(lambda q, m=m: q is m):
                        boxes += [np.asarray(e.points)[c[1:]] for c in np.asarray(e.lines).reshape(-1, 3)]
                    continue
                lo, hi = kb.view_bounds(m, outfit)  # round the costume Khubaib wears in the view
                boxes += _box_edges(np.asarray(lo) - 0.05, np.asarray(hi) + 0.05)
        if boxes:
            actor = self.plotter.add_mesh(_lines(boxes), color=self.view_style.highlight, line_width=2.5,
                                          pickable=False, name="model_highlight", reset_camera=False, lighting=False)
            depth_order.line_on_face(actor, chosen=True)
        if hasattr(self, "render_group_marks"):
            self.render_group_marks()
        self.plotter.render()

    def _items_after_change(self, bids, mids, message=""):
        """Redraw after a command changed buildings / models, and select what it made or moved."""
        self._after_model_change(select=list(bids))
        self.selected_models = set(mids)
        self._model_selection_changed()
        if message:
            self.cmd_bar.log(message)
            self.statusBar().showMessage(message + " (Ctrl+Z to undo)")

    def delete_items(self, bids, mids):
        """Erase buildings and models (one undo step). What is locked stays, and the status line says so."""
        if not bids and not mids:
            return False
        locked_b, locked_m = self.project.locked_items()
        locked_m |= opening_fit.on_buildings(self.project, set(bids) & locked_b)  # a locked house keeps its doors
        held = len(set(bids) & locked_b) + len(set(mids) & locked_m)
        going = len(bids) + len(mids) - held
        if not going:
            self.statusBar().showMessage(("It is locked" if held == 1 else f"These {held} are locked")
                                         + ": right-click > Unlock, then erase")
            return False
        self.project.remove_items(bids, mids, holes=True)
        self.hidden_models -= set(mids) - locked_m
        self.placed_list.setCurrentRow(-1)
        self._items_after_change([], [], f"Erased {going} object(s)" + (f" · {held} locked, kept" if held else ""))
        return True

    # ------------------------------------------------------------------ the commands
    def _select_step(self, what="objects"):
        if self._has_selection():
            return self._selection()
        yield _Ask("select", f"Select {what}: click buildings or models (or type ALL), then press Enter")
        bids, mids = self._selection()
        if not bids and not mids:
            raise CadInputError("Nothing selected")
        return bids, mids

    def _cmd_rectangle(self):
        self.set_mode("rect")
        self.cmd_bar.log("Click or type the first corner (e.g. 0,0), then the opposite corner (e.g. @12,8)")

    def _cmd_polygon(self):
        self.set_mode("poly")
        self.cmd_bar.log("Click or type the corners (e.g. 0,0 then @10<0, @6<90 …) · Enter finishes")

    def _cmd_pushpull(self):
        self.set_mode("pushpull")

    def _cmd_paint(self):
        self.set_mode("paint")

    def _cmd_sticker(self):
        self.set_mode("place")

    def _cmd_select(self):
        self.set_mode("select")

    def _cad_reject_overlap(self, bids, mids, *, allow_stack: bool = False, base=None):
        """*base*: Project.item_pose of things that were there, from before the command (overlap.let_go)."""
        hidden = self._overlap_hidden() if hasattr(self, "_overlap_hidden") else None
        ok, dz, ref = overlap.check_new_items(self.project, bids, mids, allow_stack=allow_stack, hidden=hidden,
                                              base=base)
        if not ok:
            if self.project.undo():
                self.project._redo.pop()
            raise CadInputError(overlap.BLOCKED_MSG if allow_stack else overlap.stopped_msg(ref))
        return dz, ref

    def _cmd_height(self):
        bids, _mids = yield from self._select_step("buildings")
        if not bids:
            raise CadInputError("HEIGHT works on buildings: select one first")
        h0 = self.project.building(bids[0]).height
        h = yield _Ask("number", "New height in metres", default=round(h0, 2))
        if h <= 0:
            raise CadInputError("The height must be more than 0")
        was = self.project.item_pose(bids, [], holes=False)
        for i, bid in enumerate(bids):
            self.project.set_building_height(bid, h, checkpoint=(i == 0))
        self._cad_reject_overlap(bids, [], allow_stack=False, base=was)
        unit = getattr(self.project, "display_unit", "m")
        self._items_after_change(bids, [], f"Height set to {cad.format_length(h, unit=unit)} on {len(bids)} building(s)")

    def _cmd_move(self):
        bids, mids = yield from self._select_step()
        base = yield _Ask("point", "Base point")
        to = yield _Ask("point", "Second point (or type @dx,dy or a distance)", base=base)
        d = np.asarray(to, float) - np.asarray(base, float)
        was = self.project.item_pose(bids, mids, holes=False)
        self.project.move_items(bids, mids, float(d[0]), float(d[1]), float(d[2]))
        self._cad_reject_overlap(bids, mids, allow_stack=False, base=was)
        unit = getattr(self.project, "display_unit", "m")
        self._items_after_change(bids, mids, f"Moved {len(bids) + len(mids)} object(s) "
                                             f"{cad.format_length(float(np.linalg.norm(d)), unit=unit)}")

    def _cmd_copy(self):
        bids, mids = yield from self._select_step()
        base = yield _Ask("point", "Base point")
        made_b, made_m = [], []
        while True:
            to = yield _Ask("point", "Second point (Enter when done)", base=base, optional=True)
            if to is None:
                break
            d = np.asarray(to, float) - np.asarray(base, float)
            nb, nm = self.project.copy_items(bids, mids, float(d[0]), float(d[1]), float(d[2]))
            dz, ref = self._cad_reject_overlap(nb, nm, allow_stack=True)
            made_b += list(nb)
            made_m += list(nm)
            note = f" ({overlap.stacked_msg(ref)})" if abs(dz) > 1e-6 and ref is not None else ""
            self._items_after_change(bids, mids, f"Copied {len(nb) + len(nm)} object(s){note}")
        if made_b or made_m:
            self._items_after_change(made_b, made_m)

    def _cmd_rotate(self):
        bids, mids = yield from self._select_step()
        base = yield _Ask("point", "Base point (the turning point)")
        angle = yield _Ask("angle", "Rotation angle in degrees (or click the new direction)", base=base)
        was = self.project.item_pose(bids, mids, holes=False)
        self.project.rotate_items(bids, mids, float(angle), origin=(float(base[0]), float(base[1])))
        self._cad_reject_overlap(bids, mids, allow_stack=False, base=was)
        self._items_after_change(bids, mids, f"Rotated {len(bids) + len(mids)} object(s) {angle:.2f}°")

    def _cmd_scale(self):
        bids, mids = yield from self._select_step()
        base = yield _Ask("point", "Base point (stays where it is)")
        f = yield _Ask("number", "Scale factor (2 = twice as big, 0.5 = half)", unit="factor")
        was = self.project.item_pose(bids, mids, holes=False)
        self.project.scale_items(bids, mids, float(f), origin=(float(base[0]), float(base[1])))
        self._cad_reject_overlap(bids, mids, allow_stack=False, base=was)
        self._items_after_change(bids, mids, f"Scaled {len(bids) + len(mids)} object(s) by {f:g}")

    def _cmd_mirror(self):
        bids, mids = yield from self._select_step()
        p1 = yield _Ask("point", "First point of the mirror line")
        p2 = yield _Ask("point", "Second point of the mirror line", base=p1)
        keep = yield _Ask("choice", "Keep the original objects?", options=[("yes", "Yes"), ("no", "No")],
                          default="yes")
        nb, nm = self.project.mirror_items(bids, mids, (float(p1[0]), float(p1[1])), (float(p2[0]), float(p2[1])),
                                           keep_original=(keep == "yes"))
        self._cad_reject_overlap(nb, nm, allow_stack=False)
        self._items_after_change(nb, nm, f"Mirrored {len(bids) + len(mids)} object(s)"
                                         + (" (originals kept)" if keep == "yes" else ""))

    def _selection_size(self, bids, mids):
        lo, hi = np.full(2, np.inf), np.full(2, -np.inf)
        for bid in bids:
            x0, y0, x1, y1 = self.project.building(bid).polygon.bounds
            lo, hi = np.minimum(lo, (x0, y0)), np.maximum(hi, (x1, y1))
        for mid in mids:
            a, b = self.project.model(mid).bounds()
            lo, hi = np.minimum(lo, a[:2]), np.maximum(hi, b[:2])
        return (hi - lo) if np.all(np.isfinite(lo)) else np.array([10.0, 10.0])

    def _cmd_array(self):
        bids, mids = yield from self._select_step()
        kind = yield _Ask("choice", "Array type", options=[("r", "Rectangular"), ("p", "Polar")], default="r")
        if kind == "r":
            w, d = self._selection_size(bids, mids) + 2.0
            rows = yield _Ask("number", "Number of rows (along Y)", unit="count", default=1)
            cols = yield _Ask("number", "Number of columns (along X)", unit="count", default=3)
            dy = 0.0
            if rows > 1:
                dy = yield _Ask("number", "Distance between rows (m)", default=round(float(d), 2))
            dx = 0.0
            if cols > 1:
                dx = yield _Ask("number", "Distance between columns (m)", default=round(float(w), 2))
            nb, nm = self.project.array_items(bids, mids, int(rows), int(cols), float(dx), float(dy))
        else:
            center = yield _Ask("point", "Centre of the array")
            count = yield _Ask("number", "Number of items, the original included", unit="count", default=6)
            total = yield _Ask("angle", "Angle to fill (degrees)", default=360.0)
            nb, nm = self.project.polar_array_items(bids, mids, int(count), (float(center[0]), float(center[1])),
                                                    float(total))
        self._cad_reject_overlap(nb, nm, allow_stack=False)
        self._items_after_change(list(bids) + list(nb), list(mids) + list(nm),
                                 f"Array made {len(nb) + len(nm)} new object(s)")

    def _cmd_offset(self):
        bids, _mids = yield from self._select_step("buildings")
        if not bids:
            raise CadInputError("OFFSET works on building footprints: select a building")
        dist = yield _Ask("number", "Offset distance (+ grows the walls out, - pulls them in)", default=1.0)
        was = self.project.item_pose(bids, [], holes=False)
        self.project.offset_buildings(bids, float(dist))
        self._cad_reject_overlap(bids, [], allow_stack=False, base=was)
        unit = getattr(self.project, "display_unit", "m")
        self._items_after_change(bids, [], f"Walls of {len(bids)} building(s) offset by {cad.format_length(dist, unit=unit)}")

    def _cmd_erase(self):
        bids, mids = yield from self._select_step()
        self.delete_items(bids, mids)

    def _cmd_undo(self):
        self.undo()

    def _cmd_redo(self):
        self.redo()

    def _cmd_distance(self):
        a = yield _Ask("point", "First point")
        b = yield _Ask("point", "Second point", base=a)
        info = cad.distance_info(tuple(a), tuple(b))
        unit = getattr(self.project, "display_unit", "m")
        self.cmd_bar.log(f"Distance = {cad.format_length(info['distance'], 3, unit=unit)} · angle {info['angle']:.1f}° · "
                         f"ΔX {info['dx']:.3f}, ΔY {info['dy']:.3f}, ΔZ {info['dz']:.3f}")
        self._add_measurement(np.asarray(a, float), np.asarray(b, float))

    def _cmd_area(self):
        pts = []
        while True:
            p = yield _Ask("points", f"Corner {len(pts) + 1}" + (" (Enter to finish)" if len(pts) >= 3 else ""),
                           base=pts[-1] if pts else None, optional=len(pts) >= 3)
            if p is None:
                if len(pts) >= 3:
                    break
                continue
            pts.append(np.asarray(p, float))
            if len(pts) >= 2:
                ring = np.vstack([*pts, pts[0]])
                self.plotter.add_mesh(_lines([ring + [0, 0, 0.06]]), color="#f59e0b", line_width=3,
                                      pickable=False, name="cmd_area", reset_camera=False, lighting=False)
                self.plotter.render()
        info = cad.area_info([tuple(p[:2]) for p in pts])
        from .. import units as _units

        unit = getattr(self.project, "display_unit", "m")
        area_str = _units.format_area(info["area"], unit=unit)
        perim_str = cad.format_length(info["perimeter"], unit=unit)
        self.cmd_bar.log(f"Area = {area_str} · perimeter {perim_str}")
        self.statusBar().showMessage(f"Area {area_str}, perimeter {perim_str}")

    def _cmd_zoom(self):
        how = yield _Ask("choice", "Zoom to", options=[("e", "Extents"), ("s", "Selected")], default="e")
        if how == "s" and self._has_selection():
            self.zoom_to_selection()
        else:
            self.reset_view()

    def zoom_to_selection(self):
        self.zoom_to_items(*self._selection())

    @staticmethod
    def items_box(prj, bids=(), mids=(), stickers=()):
        """(lo xyz, hi xyz) around these buildings, models and stickers, or None when there is nothing."""
        lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
        for bid in bids:
            b = prj.building(bid)
            if b is None:
                continue
            x0, y0, x1, y1 = b.polygon.bounds
            lo, hi = np.minimum(lo, (x0, y0, b.base_z)), np.maximum(hi, (x1, y1, b.roof_z))
        for mid in mids:
            m = prj.model(mid)
            if m is None:
                continue
            a, b = m.bounds()
            lo, hi = np.minimum(lo, a), np.maximum(hi, b)
        for st in stickers:  # centres are in the world's coordinates
            c, r = np.asarray(st.center, float), 0.5 * max(float(st.width), float(st.height), 0.1)
            lo, hi = np.minimum(lo, c - r), np.maximum(hi, c + r)
        return (lo, hi) if np.all(np.isfinite(lo)) and np.all(np.isfinite(hi)) else None

    def zoom_to_items(self, bids=(), mids=(), stickers=()) -> bool:
        """Fit every view to these buildings, models and stickers, keeping each view's direction (Zoom to in the
        Scene and Tags lists). False when there is nothing to show."""
        box = self.items_box(self.project, bids, mids, stickers)
        if box is None:
            return False
        lo, hi = box
        pad = 0.15 * max(float((hi - lo).max()), 1.0)
        bounds = (lo[0] - pad, hi[0] + pad, lo[1] - pad, hi[1] + pad, lo[2], hi[2] + pad)
        for v in self.order:
            self._fit_view(v, bounds)
        self.plotter.render()
        return True

    def layer_items(self, name):
        """(building ids, model ids) on the layer *name*."""
        bids, mids = group_tags.on_tag(self.project, name)  # with what is in the groups on it
        return sorted(bids), sorted(mids)

    def zoom_to_layer(self, name) -> bool:
        """Zoom to everything on the layer (hidden or not); says so when it is empty."""
        if not name:
            self.statusBar().showMessage("Pick a layer first")
            return False
        if not self.zoom_to_items(*self.layer_items(name)):
            self.statusBar().showMessage(f"Layer {name} has nothing on it")
            return False
        self.statusBar().showMessage(f"Zoomed to layer {name}")
        return True

    def _cmd_layer(self):
        self.go_to_step(1)
        self.layer_tree.setFocus()
        self.cmd_bar.log("Layers are on the Model page: tick = visible, New, Make current, Move here (moves the selection)")

    def _cmd_import(self):
        self.import_model_dialog()

    def _cmd_export(self):
        self.export_model_dialog()

    def _cmd_new(self):
        self.new_model_dialog()

    def _cmd_open(self):
        self.open_project()

    def _cmd_save(self):
        self.save_project()

    def _cmd_saveas(self):
        self.save_project_as()

    def _cmd_ortho(self):
        self._set_toggle("ORTHO", not self.ortho_on)

    def _cmd_grid(self):
        self._set_toggle("GRID", not self.show_ground.isChecked())

    def _escanim_targets(self):
        """Selected escalators (from selected groups or models), or all escalators in the project if none selected."""
        from ..escalator_anim import all_escalators, resolve_escalator

        prj = self.project
        targets = []
        seen = set()
        sel_groups = self.selected_group_ids() if hasattr(self, "selected_group_ids") else []
        for gid in sel_groups:
            g = prj.group(gid)
            if g is not None:
                _grp, m = resolve_escalator(prj, g)
                if m is not None and m.id not in seen:
                    seen.add(m.id)
                    targets.append(m)
        for mid in sorted(getattr(self, "selected_models", set())):
            m = prj.model(mid)
            if m is not None:
                _grp, em = resolve_escalator(prj, m)
                if em is not None and em.id not in seen:
                    seen.add(em.id)
                    targets.append(em)
        if not targets:
            for _g, m, _k, _v, _c in all_escalators(prj):
                if m.id not in seen:
                    seen.add(m.id)
                    targets.append(m)
        return targets

    def _cmd_escanim(self, arg: str = ""):
        """Control live 3D escalator / travelator animation from the command line."""
        raw = str(arg or "").strip()
        word = raw.lower()
        if not raw:
            state = self.toggle_escalator_animation()
            self.cmd_bar.log(f"Escalator animation {'on' if state else 'off'}.")
        elif word in ("on", "start"):
            self.toggle_escalator_animation(enabled=True)
            self.cmd_bar.log("Escalator animation on.")
        elif word in ("off", "stop"):
            self.toggle_escalator_animation(enabled=False)
            self.cmd_bar.log("Escalator animation off.")
        elif word in ("reverse", "flip"):
            n = self.reverse_escalator_direction()
            self.cmd_bar.log(f"Reversed direction on {n} escalator(s)." if n else "No escalators in the project.")
        elif word in ("up", "down"):
            targets = self._escanim_targets()
            if not targets:
                self.cmd_bar.log("No escalators or travelators in the project.")
                return
            for m in targets:
                self.set_escalator_animation(m, enabled=True, direction=word)
            self.cmd_bar.log(f"Escalator animation {word.upper()} ({len(targets)} unit(s)).")
        else:
            num_text = word[:-3].strip() if word.endswith("m/s") else word
            try:
                speed = float(num_text)
            except ValueError:
                self.cmd_bar.log("Usage: ESCANIM [ON|OFF|REVERSE|UP|DOWN|<speed m/s>] (e.g. ESCANIM 0.8)")
                return
            if not math.isfinite(speed) or speed <= 0:
                self.cmd_bar.log("Speed must be a positive number in m/s (e.g. ESCANIM 0.8).")
                return
            targets = self._escanim_targets()
            if not targets:
                self.cmd_bar.log("No escalators or travelators in the project.")
                return
            last_cfg = None
            for m in targets:
                last_cfg = self.set_escalator_animation(m, speed=speed)
            shown = last_cfg.speed if last_cfg is not None else speed
            self.cmd_bar.log(f"Escalator speed set to {shown:.2f} m/s ({len(targets)} unit(s)).")
        if hasattr(self, "_tray_sig"):
            self._tray_sig.pop("entity", None)
        if hasattr(self, "refresh"):
            try:
                self.refresh()
            except Exception:
                pass

    def _cmd_tiffstudio(self, arg: str = ""):
        """Open the TIFF / GeoTIFF Photo Studio (optional file path, or active ground-photo / TIFF selection)."""
        path_arg = str(arg or "").strip().strip('"').strip("'")
        if path_arg:
            self.open_tiff_studio(path=path_arg)
            return
        mids = list(sorted(getattr(self, "selected_models", set())))
        if not mids and hasattr(self, "selected_group_ids"):
            for gid in self.selected_group_ids():
                _gb, gm = self.project.group_items(gid)
                mids.extend(sorted(gm))
        photo_model = None
        for mid in mids:
            m = self.project.model(mid)
            if m is None:
                continue
            is_photo = (len(m.parts) == 1 and getattr(m.parts[0], "name", "") == "photo"
                        and getattr(m.parts[0], "image", None) is not None) or str(
                            getattr(m, "source", "")).lower().endswith((".tif", ".tiff"))
            if is_photo:
                photo_model = m
                break
        if photo_model is not None:
            self.open_tiff_studio(model=photo_model)
        else:
            self.open_tiff_studio()

    def _cmd_copytex(self, arg: str = ""):
        """Copy texture from the selected map/GeoTIFF/building/model, or enter Paint Eyedropper mode."""
        self.copy_texture_from_selection(allow_pick=True)

    def _cmd_pastetex(self, arg: str = ""):
        """Paste the copied texture (projected map or material) onto the selected buildings and/or 3D models."""
        surf = str(arg or "").strip().lower()
        surface = surf if surf in ("roof", "wall", "walls", "floor", "all") else None
        self.paste_texture_to_selection(surface=surface)

    def _cmd_maptex(self, arg: str = ""):
        """1-click project the scene's GeoTIFF / ground photo or map plate onto selected buildings and/or 3D models."""
        surf = str(arg or "").strip().lower()
        surface = surf if surf in ("roof", "wall", "walls", "floor", "all") else "roof"
        self.retexture_selected_from_map(surface=surface)

    def _cmd_dormer(self, arg: str = ""):
        """Switch to the Roof tool in Dormer (or Hip Dormer) placement mode."""
        kind = "hip_dormer" if str(arg or "").strip().lower().startswith("hip") else "dormer"
        self.set_mode("roof")
        if hasattr(self, "choose_roof_kind"):
            self.choose_roof_kind(kind)
        self.cmd_bar.log(f"Roof tool · {'Hip Dormer' if kind == 'hip_dormer' else 'Dormer'}: click a roof slope to place.")

    def _cmd_cupola(self, arg: str = ""):
        """Switch to the Roof tool in Cupola placement mode."""
        self.set_mode("roof")
        if hasattr(self, "choose_roof_kind"):
            self.choose_roof_kind("cupola")
        self.cmd_bar.log("Roof tool · Cupola: click a roof ridge or peak to place.")

    def _cmd_multitier(self, arg: str = ""):
        """Switch to the Roof tool in Multi-Tier complex roof mode."""
        self.set_mode("roof")
        if hasattr(self, "choose_roof_kind"):
            self.choose_roof_kind("multi_tier")
        self.cmd_bar.log("Roof tool · Multi-Tier: click a building to apply a multi-tier roof.")

    def _cmd_roofwing(self, arg: str = ""):
        """Switch to the Roof tool in Draw Wing manual sculpting mode."""
        self.set_mode("roof")
        if hasattr(self, "choose_roof_kind"):
            self.choose_roof_kind("wing")
        self.cmd_bar.log("Roof tool · Draw Wing: click corners for an independent roof wing, then Enter.")

    def _cmd_roofextrude(self, arg: str = ""):
        """Switch to the Roof tool in Extrude Profile 3D roof mode."""
        self.set_mode("roof")
        if hasattr(self, "choose_roof_kind"):
            self.choose_roof_kind("extrude")
        self.cmd_bar.log("Roof tool · Extrude Profile: click span start & end, set ridge rise, then pull depth.")

    def _cmd_roofsplit(self, arg: str = ""):
        """Switch to the Roof tool in Split Face mode."""
        self.set_mode("roof")
        if hasattr(self, "choose_roof_kind"):
            self.choose_roof_kind("split")
        self.cmd_bar.log("Roof tool · Split Face: click two points across a roof face to cut a fold line.")

    def _cmd_manual(self, arg: str = ""):
        """Open the searchable offline User Manual dialog."""
        topic = str(arg or "").strip()
        if topic:
            from . import help_dialog
            key = topic.lower()
            if key in getattr(help_dialog, "_SECTION_ALIASES", {}):
                self.show_guide(key)
            else:
                help_dialog.open_help_dialog(self, tab="manual", query=topic)
            self.cmd_bar.log(f"Opened User Manual ({topic}).")
        else:
            self.show_guide("manual")
            self.cmd_bar.log("Opened User Manual & Keyboard Shortcuts (F1).")

    def _cmd_shortcuts(self, arg: str = ""):
        """Open the searchable Help dialog directly on Keyboard Shortcuts & CAD Commands."""
        self.open_keyboard_shortcuts()
        self.cmd_bar.log("Opened Keyboard Shortcuts & CAD Commands (Ctrl+/).")

    def _cmd_outliner(self, arg: str = ""):
        """Open and refresh the SketchUp Outliner panel."""
        if hasattr(self, "open_panel") and "outliner" in getattr(self, "tray_actions", {}):
            self.open_panel("outliner")
        if hasattr(self, "refresh_outliner"):
            self.refresh_outliner()
        self.cmd_bar.log("Opened Outliner panel.")

    def _cmd_fog(self, arg: str = ""):
        """Open the SketchUp Fog panel, or toggle fog with FOG ON / FOG OFF."""
        token = str(arg or "").strip().lower()
        if token in ("on", "true", "1", "enable"):
            if hasattr(self, "set_fog"):
                self.set_fog(True)
            self.cmd_bar.log("Fog enabled.")
            return
        if token in ("off", "false", "0", "disable"):
            if hasattr(self, "set_fog"):
                self.set_fog(False)
            self.cmd_bar.log("Fog disabled.")
            return
        if hasattr(self, "open_panel") and "fog" in getattr(self, "tray_actions", {}):
            self.open_panel("fog")
        self.cmd_bar.log("Opened Fog panel (use FOG ON / FOG OFF to toggle directly).")

    def _cmd_twopoint(self, arg: str = ""):
        """Activate (or deactivate with OFF) SketchUp Two-Point Perspective camera mode."""
        token = str(arg or "").strip().lower()
        on = token not in ("off", "false", "0", "disable")
        if hasattr(self, "set_two_point_perspective"):
            self.set_two_point_perspective(on)
        self.cmd_bar.log("Two-Point Perspective enabled." if on else "Two-Point Perspective disabled.")

    def _cmd_hide(self, arg: str = ""):
        """Hide selected buildings and models (SketchUp Edit › Hide)."""
        n = self.su_hide_selection() if hasattr(self, "su_hide_selection") else 0
        self.cmd_bar.log(f"Hidden {n} object(s)." if n else "Nothing selected to hide.")

    def _cmd_unhide(self, arg: str = ""):
        """Unhide last hidden batch (or UNHIDE ALL / UNHIDE SELECTED)."""
        token = str(arg or "").strip().lower()
        if token == "all":
            return self._cmd_unhideall("")
        if token in ("selected", "sel"):
            n = self.su_unhide_selected() if hasattr(self, "su_unhide_selected") else 0
            self.cmd_bar.log(f"Unhid {n} selected object(s)." if n else "No selected hidden objects to unhide.")
            return
        n = self.su_unhide_last() if hasattr(self, "su_unhide_last") else 0
        self.cmd_bar.log(f"Unhid last {n} object(s)." if n else "Nothing hidden to unhide.")

    def _cmd_unhideall(self, arg: str = ""):
        """Restore all hidden buildings and models."""
        n = self.su_unhide_all() if hasattr(self, "su_unhide_all") else 0
        self.cmd_bar.log(f"Unhid all {n} object(s)." if n else "Nothing was hidden.")

    def _cmd_tagfolder(self, arg: str = ""):
        """Create a SketchUp Tag Folder (interactive prompt if no name is given)."""
        name = str(arg or "").strip()
        if name:
            if hasattr(self, "add_tag_folder"):
                created = self.add_tag_folder(name)
                self.cmd_bar.log(f"Added tag folder '{created}'.")
        elif hasattr(self, "add_tag_folder_interactive"):
            created = self.add_tag_folder_interactive()
            if created:
                self.cmd_bar.log(f"Added tag folder '{created}'.")

    def _cmd_sketchup(self, arg: str = ""):
        """Activate SketchUp workspace layout (Large Tool Set + Default Tray), or SKETCHUP OFF to restore."""
        token = str(arg or "").strip().lower()
        if token in ("off", "postterra", "default"):
            if hasattr(self, "use_postterra_layout"):
                self.use_postterra_layout()
            self.cmd_bar.log("Restored PostTerra workspace layout.")
            return
        if hasattr(self, "use_sketchup_layout"):
            self.use_sketchup_layout()
        self.cmd_bar.log("Activated SketchUp workspace layout (Large Tool Set + Default Tray).")

    def _cmd_help(self):
        self.cmd_bar.show_history(True)  # a long list: the messages open above the command row
        self.cmd_bar.log("Commands (short form in brackets):")
        for c in cad.COMMANDS:
            short = f" ({', '.join(c.aliases)})" if c.aliases else ""
            self.cmd_bar.log(f"  {c.name.upper()}{short} - {c.help}")
        self.cmd_bar.log("  ESCANIM (escalatoranim) - Animate escalators/travelators: "
                         "ON, OFF, REVERSE, UP, DOWN, or speed in m/s (e.g. ESCANIM 0.8).")
        self.cmd_bar.log("  TIFFSTUDIO (photoshop) - Open TIFF / GeoTIFF Photo Studio to cut and enhance "
                         "TIFF or ground photo imagery (optional file path).")
        self.cmd_bar.log("  COPYTEX (sampletex) - Copy texture from selected map/GeoTIFF/face, or turn on Paint Eyedropper.")
        self.cmd_bar.log("  PASTETEX - Paste copied texture or projected map onto selected buildings and 3D models.")
        self.cmd_bar.log("  MAPTEX - 1-click retexture selected buildings and 3D models directly from the scene's map/GeoTIFF.")
        self.cmd_bar.log("  DORMER [hip] - Place a gable or hip dormer add-on on a roof slope.")
        self.cmd_bar.log("  CUPOLA - Place a cupola/lantern add-on on a roof ridge or peak.")
        self.cmd_bar.log("  MULTITIER - Switch Roof tool to Multi-Tier complex roof.")
        self.cmd_bar.log("  ROOFWING (manualroof) - Switch Roof tool to Draw Wing (multi-height manual roof wings).")
        self.cmd_bar.log("  ROOFEXTRUDE - Switch Roof tool to Extrude Profile (3D gable/shed/butterfly roof extrusion).")
        self.cmd_bar.log("  ROOFSPLIT - Switch Roof tool to Split Face (draw fold lines on a roof for Fold / Pull).")
        self.cmd_bar.log("  MANUAL (usermanual) - Open the searchable offline User Manual (F1).")
        self.cmd_bar.log("  SHORTCUTS (keys) - Open the Keyboard Shortcuts & CAD Commands cheat-sheet (Ctrl+/).")
        self.cmd_bar.log("  FREEHAND - Switch to the SketchUp Freehand drawing tool.")
        self.cmd_bar.log("  ARC (arccenter) - Switch to the Center-Point Arc drawing tool (type radius, angle, or 24s).")
        self.cmd_bar.log("  PIE - Switch to the Center-Point Pie / Sector drawing tool (type radius, angle, or 24s).")
        self.cmd_bar.log("  OUTLINER - Open the hierarchical SketchUp Outliner panel.")
        self.cmd_bar.log("  FOG [ON|OFF] - Open the Fog panel or toggle distance fog on/off.")
        self.cmd_bar.log("  TWOPOINT (2pp) [OFF] - Enable or disable Two-Point Perspective camera mode.")
        self.cmd_bar.log("  HIDE / UNHIDE / UNHIDEALL - Hide selection, restore last hidden batch, or restore all hidden objects.")
        self.cmd_bar.log("  TAGFOLDER [name] - Create a SketchUp Tag Folder to group and toggle tags together.")
        self.cmd_bar.log("  SKETCHUP (sketchupmode) [OFF] - Switch to the SketchUp layout (Large Tool Set + Default Tray).")
        self.cmd_bar.log("Points: 10,5 absolute · @3,4 from the last point · @10<30 distance<angle · "
                         "or a length in the direction of the mouse")

    # ------------------------------------------------------------------ importing and exporting models
    def import_model_dialog(self, path=None):
        if self.is_presenting:
            self.leave_present()
        if path is None:  # several can be picked (Ctrl+A picks all): they come in one after another
            for p in self._ask_open_paths("Import 3D models (Ctrl+A picks all)", model_filter()):
                self.import_model_dialog(p)  # into the import queue, in the order picked
            return
        if _map_file(path):  # Google Earth or a geodatabase: through its own import, to its place, in the queue
            self._import_queue.append((str(path), None, None))
            if not self._importing:
                self._next_import()
            return
        up = {0: "auto", 1: "z", 2: "y"}[self.up_axis.currentIndex()]
        unit = self.import_units.currentData()
        if Path(path).suffix.lower() in OWN_EXTS - NO_UNIT:  # its reader gives metres
            unit = 1.0
        if unit is None:  # Auto: 3MF files say millimetres, Collada files say their unit; others are metres
            from ..loaders import declared_unit_scale
            unit = declared_unit_scale(path) or 1.0
        self._import_queue.append((str(path), up, float(unit)))
        if not self._importing:
            self._next_import()

    def _next_import(self):
        """Imports run one after another (several dropped files must not change the project at once)."""
        if not self._import_queue:
            self._importing = False
            return
        self._importing = True
        path, up, unit = self._import_queue.pop(0)
        prj = self.project
        kind = _map_file(path)
        if kind:  # as ☰ Map → Import Google Earth / File Geodatabase do it (ui/maptools.py)
            if hasattr(self, "cancel_command"):
                self.cancel_command(quiet=True)
            spin = getattr(self, "new_h", None)  # outlines with no height in the file get the drawing height
            height = (float(spin.value()) if spin is not None else 0.0) or 6.0

        def work():
            try:
                if kind == "kmz":
                    return prj.import_kmz(path, height=height), None
                if kind == "gdb":
                    return prj.import_gdb(path, height=height), None
                if Path(path).suffix.lower() in IFC_EXTS:  # each wall, window ... as a thing of its own
                    from ..ifc_import import bring_in

                    return bring_in(prj, path), None
                return prj.import_model(path, up_axis=up, unit_scale=unit), None
            except Exception as e:  # reported on the main thread, and the queue goes on
                return None, e

        def done(result):
            model, err = result
            try:
                if err is not None and type(err).__name__ == "SketchUpUnavailable":
                    self.statusBar().clearMessage()
                    name, said = Path(path).name, str(err)  # once: a reason that names the file needs no lead-in
                    self.show_sketchup_setup(said if name in said else f"Couldn't open {name}. {said}")
                elif err is not None:
                    self.statusBar().clearMessage()
                    self.error(f"Couldn't import {Path(path).name}: {err}")
                elif kind:  # what came in, its notes and the place, as the map imports say it
                    self._kmz_imported(model, path)
                else:
                    self._model_imported(model, path)
            finally:
                self._next_import()

        self.run_task(f"Importing {Path(path).name}…", work, done)

    def _model_imported(self, m, path):
        if Path(path).suffix.lower() in IFC_EXTS:
            return self._mt_ifc_imported(m, path)
        self._remember_file(path)
        self._after_model_change()
        self.selected_models = {m.id}
        self._model_selection_changed()
        self.reset_view()
        self.go_to_step(1)
        tris = sum(len(p.faces) for p in m.parts)
        msg = f"Imported '{m.name}' ({tris:,} triangles)"
        if getattr(m, "import_note", ""):  # a file read only in part: say what is missing
            msg += f" ({m.import_note})"
        self.cmd_bar.log(msg + " · MOVE, ROTATE, SCALE or drag it with Move (M)")
        self.statusBar().showMessage(msg + " (Ctrl+Z to undo)")
        self._suggest_compact()  # a heavy model: say how to make it lighter

    def import_dxf_dialog(self, path=None):
        """Import an AutoCAD DXF or DWG drawing: its closed outlines become buildings, on layers named after its
        layers. A window first asks which layers, the height for outlines without one, and the drawing's unit."""
        from .. import dxf_import
        from .dwg_dialog import configured_converter, ensure_dwg_converter

        if self.is_presenting:
            self.leave_present()
        if not dxf_import.available():
            return self.error("Importing AutoCAD drawings needs the ezdxf package. Install it with:  "
                              "python -m pip install ezdxf")
        if path is None:  # several can be picked: each asks for its layers in turn
            paths = self._ask_open_paths("Import AutoCAD drawings (DXF / DWG)",
                                         "AutoCAD drawings (*.dxf *.dwg);;All files (*)")
            if len(paths) > 1:
                if any(p.lower().endswith(".dwg") for p in paths):
                    if ensure_dwg_converter(self, offer_dxf_fallback=False, mode="read") != "ready":
                        paths = [p for p in paths if not p.lower().endswith(".dwg")]
                        if not paths:
                            return
                return self.open_many(paths, self.import_dxf_dialog)
            path = paths[0] if paths else ""
            if not path:
                return
        path = str(path)
        conv = None
        if path.lower().endswith(".dwg"):
            if ensure_dwg_converter(self, offer_dxf_fallback=False, mode="read") != "ready":
                return
            conv = configured_converter()
        self.cancel_command(quiet=True)
        self.run_task(f"Reading {Path(path).name}…", lambda: dxf_import.read_dxf(path, converter=conv),
                      lambda drawing: self._dxf_read(drawing, path))

    def _dxf_read(self, drawing, path):
        from .dxf_dialog import DxfImportDialog

        dlg = DxfImportDialog(drawing, height=self.new_h.value() or 6.0, parent=self)
        if dlg.exec() != QtWidgets.QDialog.Accepted:
            return
        c = dlg.choices()
        if dlg.everything():
            return self._fx_dxf_as_drawn(drawing, path, c["layers"], c["unit_scale"])  # ui/file_extras.py
        try:
            new = self.project.import_dxf(drawing, **c)
        except ValueError as e:
            return self.error(str(e))
        self._remember_file(path)
        ids = [b.id for b in new]
        self._after_model_change(select=ids)
        self.reset_view()
        self.go_to_step(1)
        layers = len({b.layer for b in new})
        msg = (f"Imported {len(new):,} building{'' if len(new) == 1 else 's'} from {Path(path).name} "
               f"({layers} layer{'' if layers == 1 else 's'})")
        self.cmd_bar.log(msg + " · Push/Pull (P) a roof to change a height")
        self.statusBar().showMessage(msg + " (Ctrl+Z to undo)")

    # ------------------------------------------------------------------ ArcGIS scene layer packages (SLPK)
    def import_geo_dialog(self):
        """Pick an ArcGIS scene layer package (.slpk) to bring in at its real place (Google Earth files and
        geodatabases have their own Import items)."""
        paths = self._ask_open_paths("Import ArcGIS scene layer packages",
                                     "ArcGIS scene layer package (*.slpk);;All files (*)")
        if paths:
            self.open_many(paths, self.import_geo_file)

    @staticmethod
    def _geo_display_path(path) -> Path:
        return Path(path)

    def import_geo_file(self, path):
        """Bring in a scene layer package (.slpk) at its real place. It reads on a helper thread and is one undo
        step."""
        if self.is_presenting:
            self.leave_present()
        self.cancel_command(quiet=True)
        return self._run_geo_import(str(path), None, None)

    def _run_geo_import(self, path, layers, height):
        prj = self.project
        name = self._geo_display_path(path).name
        h = float(height) if height is not None else float(self.new_h.value()) or 6.0

        def place(content):
            try:
                r = prj.import_geo(path, h, content=content)
            except ValueError as e:
                return self.error(str(e))
            self._geo_imported(r, path)

        self.run_task(f"Importing {name}…", lambda: prj.read_geo(path), place)

    def _geo_imported(self, r, path):
        shown = self._geo_display_path(path)
        self._remember_file(str(shown))
        self._after_model_change(select=[b.id for b in r.buildings])
        self.selected_models = {m.id for m in r.models}
        self._model_selection_changed()
        self.reset_view()
        self.go_to_step(1)
        bits = []
        if r.buildings:
            bits.append(f"{len(r.buildings):,} building{'' if len(r.buildings) == 1 else 's'}")
        if r.models:
            bits.append(f"{len(r.models):,} model{'' if len(r.models) == 1 else 's'}")
        msg = f"Imported {' and '.join(bits)} from {shown.name}, {r.placed}"
        if r.distance_m is not None and r.distance_m > 2000:
            msg += f" · {r.distance_m / 1000:.1f} km from the rest of the design"
        for note in r.notes:
            self.cmd_bar.log(note)
        self.cmd_bar.log(msg)
        self.statusBar().showMessage(msg + " (Ctrl+Z to undo)")

    # ------------------------------------------------------------------ one Export window
    def export_dialog(self):
        """The Export window: every ticked format in one go (its "Find it on the map…" opens the Location window
        on top and the Export window carries on when it closes)."""
        from .export_dialog import ExportDialog

        if self.is_presenting:
            self.leave_present()
        dlg = ExportDialog(self.project, self)
        if dlg.exec() == QtWidgets.QDialog.Accepted:
            self.export_all(dlg.choice())

    def export_all(self, choice: dict) -> None:
        """Write every format in *choice* (ExportDialog.choice) in one task, then offer to show the folder."""
        from .export_dialog import write_exports

        prj = self.project
        if choice.get("only_selected"):
            prj = self._fx_selected_project()  # ui/file_extras.py
        folder = Path(choice["folder"])

        def done(written):
            msg = (f"Exported {len(written)} file{'' if len(written) == 1 else 's'} to {folder}: "
                   + ", ".join(p.name for p in written))
            self.statusBar().showMessage(msg)
            self.cmd_bar.log(msg)
            if hasattr(self, "_pet_react"):
                self._pet_react("export")
            if self.synchronous:
                return
            box = QtWidgets.QMessageBox(QtWidgets.QMessageBox.Information, "Export",
                                        f"Exported {len(written)} file{'' if len(written) == 1 else 's'} to "
                                        f"{folder}.", parent=self)
            show = box.addButton("Show in folder", QtWidgets.QMessageBox.ActionRole)
            box.addButton(QtWidgets.QMessageBox.Close)
            box.exec()
            if box.clickedButton() is show:
                QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(folder)))

        from ..skp_save import busy_label  # a big design says how long its SketchUp file takes

        label = busy_label("Exporting…", prj) if ".skp" in choice["kinds"] else "Exporting…"
        self.run_task(label, lambda: write_exports(prj, choice), done)

    def export_model_dialog(self, suffix=None):
        formats = export_formats()
        order = list(formats)
        if suffix is not None:
            order = [suffix] + [e for e in order if e != suffix]
        filters = [f"{formats[e]} (*{e})" for e in order]
        base = Path(self.project.source).stem if self.project.source else "design"
        path, chosen = QtWidgets.QFileDialog.getSaveFileName(self, "Export 3D model", base + order[0],
                                                             ";;".join(filters))
        if not path:
            return
        if Path(path).suffix.lower() not in formats:
            path += order[filters.index(chosen)] if chosen in filters else order[0]
        if Path(path).suffix.lower() == ".skp" and not self.sketchup_ready_or_explain():
            return
        georef = self.georef.isChecked()
        from ..skp_save import busy_label  # a big design says how long its SketchUp file takes

        label = busy_label("Exporting…", self.project) if Path(path).suffix.lower() == ".skp" else "Exporting…"
        def _done(_r):
            self.statusBar().showMessage(f"Saved {path}")
            self.cmd_bar.log(f"Exported {Path(path).name}")
            if hasattr(self, "_pet_react"):
                self._pet_react("export")

        self.run_task(label, lambda: self.project.export_3d(path, georeferenced=georef), _done)

    # ------------------------------------------------------------------ the Model page: selected model + layers
    def _build_import_options(self):
        g = QtWidgets.QGroupBox("Import options")
        f = QtWidgets.QFormLayout(g)
        self.up_axis = QtWidgets.QComboBox()
        self.up_axis.addItems(["Auto (OBJ/GLB/DAE: Y up, others: Z up)", "Z up", "Y up"])
        self.up_axis.setToolTip("Which axis points to the sky in the model file.")
        self.import_units = QtWidgets.QComboBox()
        for label, scale in UNITS:
            self.import_units.addItem(label, scale)
        self.import_units.setToolTip("The unit the model file was drawn in; it is converted to metres.")
        f.addRow("Up axis", self.up_axis)
        f.addRow("File units", self.import_units)
        return g

    def _build_model_box(self):
        self._cad_state()
        g = QtWidgets.QGroupBox("Selected model")
        v = QtWidgets.QVBoxLayout(g)
        f = QtWidgets.QFormLayout()
        self.mdl_name = QtWidgets.QLineEdit(placeholderText="Name")
        self.mdl_name.setToolTip("Type a name and press Enter")
        self.mdl_name.returnPressed.connect(self._rename_selected_model)
        self.mdl_info = QtWidgets.QLabel()
        self.mdl_info.setWordWrap(True)
        self.mdl_info.setProperty("muted", True)
        self.mdl_layer = QtWidgets.QComboBox()
        self.mdl_layer.activated.connect(lambda *_: self._move_selection_to_layer(self.mdl_layer.currentText()))
        f.addRow("Name", self.mdl_name)
        f.addRow("Layer", self.mdl_layer)
        v.addLayout(f)
        v.addWidget(self.mdl_info)
        row = QtWidgets.QHBoxLayout()
        colour = QtWidgets.QPushButton("Colour…")
        colour.clicked.connect(self._pick_model_colour)
        own = QtWidgets.QPushButton("File colours")
        own.setToolTip("Go back to the colours and textures from the file")
        own.clicked.connect(lambda: self._set_model_colour(None))
        row.addWidget(colour)
        row.addWidget(own)
        v.addLayout(row)
        # ---- Copy & Paste texture (1-click transfer between models or from clipboard images)
        tex_preview = QtWidgets.QHBoxLayout()
        tex_preview.setSpacing(6)
        self.mdl_tex_thumb = QtWidgets.QLabel()
        self.mdl_tex_thumb.setFixedSize(24, 24)
        self.mdl_tex_thumb.setScaledContents(True)
        self.mdl_tex_thumb.setStyleSheet("border: 1px solid rgba(255,255,255,0.22); border-radius: 4px;")
        self.mdl_tex_thumb.setVisible(False)
        self.mdl_tex_label = QtWidgets.QLabel("Tip: Copy texture, or paste any image (Win+Shift+S / Copy image)")
        self.mdl_tex_label.setWordWrap(True)
        self.mdl_tex_label.setProperty("muted", True)
        tex_preview.addWidget(self.mdl_tex_thumb)
        tex_preview.addWidget(self.mdl_tex_label, 1)
        v.addLayout(tex_preview)
        tex_row = QtWidgets.QHBoxLayout()
        copy_tex = QtWidgets.QPushButton("Copy texture")
        copy_tex.setToolTip("Copy this model's texture so you can paste it onto other models (Ctrl+Shift+C)")
        copy_tex.clicked.connect(lambda: self.copy_model_texture())
        paste_tex = QtWidgets.QPushButton("Paste texture")
        paste_tex.setToolTip("Paste the copied texture — or any image copied from your browser, screenshot "
                             "(Win+Shift+S), or File Explorer — onto the selected model(s) (Ctrl+Shift+V)")
        paste_tex.clicked.connect(lambda: self.paste_model_texture())
        tex_row.addWidget(copy_tex)
        tex_row.addWidget(paste_tex)
        v.addLayout(tex_row)
        tex_row2 = QtWidgets.QHBoxLayout()
        tex_file = QtWidgets.QPushButton("Texture file…")
        tex_file.setToolTip("Pick a PNG/JPG/WebP image file and apply it directly as this model's texture")
        tex_file.clicked.connect(lambda: self.pick_texture_file_for_models())
        open_mats = QtWidgets.QPushButton("Materials…")
        open_mats.setToolTip("Open the Materials panel (presets, ambientCG, Paste from clipboard)")
        open_mats.clicked.connect(lambda: self.open_panel("materials"))
        tex_row2.addWidget(tex_file)
        tex_row2.addWidget(open_mats)
        v.addLayout(tex_row2)
        self.mdl_tex_fit = QtWidgets.QCheckBox("Fit photo to faces (instead of tiling)")
        self.mdl_tex_fit.setToolTip("When checked, pasted textures stretch once across each face instead of "
                                    "repeating by Tile width × height.")
        v.addWidget(self.mdl_tex_fit)
        self.mdl_copy_tex_btn = copy_tex
        self.mdl_paste_tex_btn = paste_tex
        self.mdl_tex_file_btn = tex_file
        row = QtWidgets.QHBoxLayout()
        hide = QtWidgets.QPushButton("Hide")
        hide.clicked.connect(self._toggle_selected_models_hidden)
        delete = QtWidgets.QPushButton("Delete")
        delete.clicked.connect(lambda: self.delete_items([], sorted(self.selected_models)))
        row.addWidget(hide)
        row.addWidget(delete)
        v.addLayout(row)
        find = QtWidgets.QPushButton("Find location on the map…")
        find.setToolTip("Where is this model on Earth? Shows where its file put it, with the street address, and "
                        "looks its name up on the map (\"101_Segi_College\" finds Segi College). Or type a "
                        "building, road or place name. Same as typing LOCATE.")
        find.clicked.connect(lambda: self.find_location())
        v.addWidget(find)
        self.mdl_find_btn = find
        self.mdl_hide_btn = hide
        self.model_box = g
        g.setVisible(False)
        return g

    def _sync_model_box(self):
        if not hasattr(self, "model_box"):
            return
        mids = sorted(self.selected_models)
        self.model_box.setVisible(bool(mids))
        if hasattr(self, "_sync_model_texture_ui"):
            self._sync_model_texture_ui()
        if not mids:
            return
        models = [self.project.model(i) for i in mids]
        models = [m for m in models if m is not None]
        one = models[0] if len(models) == 1 else None
        self.model_box.setTitle("Selected model" if one is not None else f"{len(models)} models selected")
        self.mdl_name.setEnabled(one is not None)
        self.mdl_name.setText(one.name if one is not None else "")
        tris = sum(len(p.faces) for m in models for p in m.parts)
        size = ""
        if one is not None:
            lo, hi = one.bounds()
            e = np.asarray(hi) - np.asarray(lo)
            size = f" · {e[0]:.2f} × {e[1]:.2f} × {e[2]:.2f} m"
            if one.source:
                size += f"\nFrom {Path(one.source).name}"
        self.mdl_info.setText(f"{tris:,} triangles{size}")
        self._fill_layer_combo(self.mdl_layer, one.layer if one is not None else None)
        hidden = all(m.id in self.hidden_models for m in models)
        self.mdl_hide_btn.setText("Show" if hidden else "Hide")
        if hasattr(self, "_sync_model_texture_ui"):
            self._sync_model_texture_ui()

    def _rename_selected_model(self):
        if len(self.selected_models) == 1:
            mid = next(iter(self.selected_models))
            self.project.rename_model(mid, self.mdl_name.text().strip() or self.project.model(mid).name)
            self._tree_timer.start()
            self.statusBar().showMessage("Model renamed (Ctrl+Z to undo)")

    def _pick_model_colour(self):
        if not self.selected_models:
            return
        m = self.project.model(next(iter(self.selected_models)))
        start = QtGui.QColor(*(m.color or (200, 200, 200)))
        c = QtWidgets.QColorDialog.getColor(start, self, "Model colour")
        if c.isValid():
            self._set_model_colour((c.red(), c.green(), c.blue()))

    def _set_model_colour(self, rgb):
        for i, mid in enumerate(sorted(self.selected_models)):
            self.project.set_model_color(mid, rgb)
            if i == 0 and len(self.selected_models) > 1:
                pass
        self.render_model()
        self.statusBar().showMessage("Model colour changed (Ctrl+Z to undo)")

    def _toggle_selected_models_hidden(self):
        mids = set(self.selected_models)
        hide = not all(m in self.hidden_models for m in mids)
        self.hidden_models = (self.hidden_models | mids) if hide else (self.hidden_models - mids)
        self.render_model()
        self.render_stickers()
        self._sync_model_box()
        if hasattr(self, "render_photo_grips"):
            self.render_photo_grips()

    def set_model_hidden(self, mid, hidden=True):
        (self.hidden_models.add if hidden else self.hidden_models.discard)(mid)
        self.render_model()
        self.render_stickers()
        self._sync_model_box()
        if hasattr(self, "render_photo_grips"):
            self.render_photo_grips()
        if hasattr(self, "_map_timer"):  # a hidden photo isn't the map any more (ui/maplayer.py)
            self.map_follow()

    # ---- layers
    def _build_layers_box(self):
        self._cad_state()
        g = QtWidgets.QGroupBox("Layers")
        v = QtWidgets.QVBoxLayout(g)
        t = QtWidgets.QTreeWidget()
        t.setColumnCount(2)
        t.setHeaderLabels(["Layer (tick = visible)", "Locked"])
        t.header().setSectionResizeMode(0, QtWidgets.QHeaderView.Stretch)
        t.header().setSectionResizeMode(1, QtWidgets.QHeaderView.ResizeToContents)
        t.setRootIsDecorated(False)
        t.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        t.setEditTriggers(QtWidgets.QAbstractItemView.DoubleClicked | QtWidgets.QAbstractItemView.EditKeyPressed)
        t.itemChanged.connect(self._layer_item_changed)
        t.itemDoubleClicked.connect(lambda item, col: self._make_layer_current(item) if col == 1 else None)
        t.setContextMenuPolicy(Qt.CustomContextMenu)
        t.customContextMenuRequested.connect(self._layer_menu)
        self.layer_tree = t
        v.addWidget(t)
        grid = QtWidgets.QGridLayout()
        buttons = (("New", self._new_layer, "Add a layer"),
                   ("Zoom to layer", lambda: self.zoom_to_layer(self._current_layer_item_name()),
                    "Zoom the view to everything on this layer"),
                   ("Make current", lambda: self._make_layer_current(self.layer_tree.currentItem()),
                    "New buildings and imported models go on the current layer"),
                   ("Move here", lambda: self._move_selection_to_layer(self._current_layer_item_name()),
                    "Put the selected buildings and models on this layer"),
                   ("Colour…", self._pick_layer_colour, "The colour of this layer's outlines"),
                   ("Delete", self._delete_layer, "Delete the layer; what is on it moves to layer 0"))
        for i, (text, fn, tip) in enumerate(buttons):
            b = QtWidgets.QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(fn)
            grid.addWidget(b, i // 2, i % 2)
        v.addLayout(grid)
        self.layers_box = g
        self._refresh_layers()
        return g

    def _fit_layer_tree(self):
        """As tall as its layers (up to six rows, then it scrolls), not a fixed block that is mostly empty."""
        t = self.layer_tree
        row = t.sizeHintForRow(0) if t.topLevelItemCount() else t.fontMetrics().height() + 6
        rows = min(max(t.topLevelItemCount(), 1), 6)
        t.setFixedHeight(t.header().sizeHint().height() + rows * max(row, 1) + 2 * t.frameWidth() + 4)

    def _refresh_layers(self):
        if not hasattr(self, "layer_tree") or not hasattr(self.project, "layers"):
            return
        t = self.layer_tree
        keep = self._current_layer_item_name()
        t.blockSignals(True)
        t.clear()
        for layer in self.project.layers:
            current = layer.name == self.project.current_layer
            it = QtWidgets.QTreeWidgetItem([layer.name + ("  (current)" if current else ""), ""])
            it.setData(0, Qt.UserRole, layer.name)
            flags = it.flags() | Qt.ItemIsUserCheckable
            if layer.name != "0":
                flags |= Qt.ItemIsEditable
            it.setFlags(flags)
            it.setCheckState(0, Qt.Checked if layer.visible else Qt.Unchecked)
            it.setCheckState(1, Qt.Checked if layer.locked else Qt.Unchecked)
            pm = QtGui.QPixmap(12, 12)
            pm.fill(QtGui.QColor(*layer.color))
            it.setIcon(0, QtGui.QIcon(pm))
            if current:
                font = it.font(0)
                font.setBold(True)
                it.setFont(0, font)
            t.addTopLevelItem(it)
            if layer.name == keep:
                t.setCurrentItem(it)
        t.blockSignals(False)
        self._fit_layer_tree()
        for combo in (getattr(self, "mdl_layer", None),):
            if combo is not None:
                one = self.project.model(next(iter(self.selected_models))) if len(self.selected_models) == 1 else None
                self._fill_layer_combo(combo, one.layer if one is not None else None)

    def _fill_layer_combo(self, combo, current):
        combo.blockSignals(True)
        combo.clear()
        for layer in self.project.layers:
            combo.addItem(layer.name)
        if current is not None:
            combo.setCurrentText(current)
        else:
            combo.setCurrentIndex(-1)
        combo.blockSignals(False)

    def _current_layer_item_name(self):
        it = self.layer_tree.currentItem() if hasattr(self, "layer_tree") else None
        return it.data(0, Qt.UserRole) if it is not None else None

    def _layer_menu(self, pos):
        """Right-click on a layer: Zoom to layer first, then what the buttons under the list do."""
        item = self.layer_tree.itemAt(pos)
        if item is None:
            return
        self.layer_tree.setCurrentItem(item)
        menu = self.layer_menu_for(item)
        menu.exec(self.layer_tree.viewport().mapToGlobal(pos))

    def layer_menu_for(self, item) -> QtWidgets.QMenu:
        name = item.data(0, Qt.UserRole)
        menu = QtWidgets.QMenu(self)
        bids, mids = self.layer_items(name)
        zoom = menu.addAction("Zoom to layer", lambda: self.zoom_to_layer(name))
        zoom.setEnabled(bool(bids or mids))
        menu.addAction("Select everything on it", lambda: self._set_selection(set(bids), set(mids)))
        menu.addSeparator()
        menu.addAction("Make current", lambda: self._make_layer_current(item))
        menu.addAction("Move selection here", lambda: self._move_selection_to_layer(name))
        menu.addAction("Colour…", self._pick_layer_colour)
        if name != "0":
            menu.addAction("Rename", lambda: self.layer_tree.editItem(item, 0))
            menu.addSeparator()
            menu.addAction("Delete layer", self._delete_layer)
        return menu

    def _layer_item_changed(self, item, col):
        name = item.data(0, Qt.UserRole)
        layer = self.project.layer(name)
        if layer is None:
            return
        try:
            if col == 0 and (item.checkState(0) == Qt.Checked) != layer.visible:
                self.project.set_layer_visible(name, item.checkState(0) == Qt.Checked)
                self._layers_changed(f"Layer {name} {'shown' if layer.visible else 'hidden'}", later=True)
                return
            if col == 1 and (item.checkState(1) == Qt.Checked) != layer.locked:
                self.project.set_layer_locked(name, item.checkState(1) == Qt.Checked)
                self._layers_changed(f"Layer {name} {'locked' if layer.locked else 'unlocked'}", later=True)
                return
            text = item.text(0).replace("  (current)", "").strip()
            if col == 0 and text and text != name:
                self.project.rename_layer(name, text)
                self._layers_changed(f"Layer renamed to {text}", later=True)
        except ValueError as e:
            self.statusBar().showMessage(str(e))
            if isinstance(self, QtCore.QObject):
                QtCore.QTimer.singleShot(0, self, self._refresh_layers)
            else:
                QtCore.QTimer.singleShot(0, self._refresh_layers)

    def _layers_changed(self, message="", later=False):
        """Redraw after a layer change. *later*: the change came from a row of the Layers list, which Qt is still
        updating, so the list is rebuilt once that is over (rebuilding it now deletes that row under Qt's feet and
        can crash the app)."""
        self._snap_cache = None
        if later:
            if isinstance(self, QtCore.QObject):
                QtCore.QTimer.singleShot(0, self, self._refresh_layers)
            else:
                QtCore.QTimer.singleShot(0, self._refresh_layers)
        else:
            self._refresh_layers()
        self.render_model()
        self.render_stickers()
        self.render_outlines()
        if hasattr(self, "render_photo_grips"):
            self.render_photo_grips()
        self._tree_timer.start()
        if message:
            self.statusBar().showMessage(message + " (Ctrl+Z to undo)")

    def _new_layer(self):
        n = 1
        names = {l.name for l in self.project.layers}
        while f"Layer {n}" in names:
            n += 1
        name, ok = QtWidgets.QInputDialog.getText(self, "New layer", "Name", text=f"Layer {n}")
        if ok and name.strip():
            try:
                self.project.add_layer(name.strip())
                self.project.set_current_layer(name.strip())
            except ValueError as e:
                return self.error(str(e))
            self._layers_changed(f"Layer {name.strip()} added and made current")

    def _make_layer_current(self, item):
        if item is not None:
            self.project.set_current_layer(item.data(0, Qt.UserRole))
            self._refresh_layers()
            self.statusBar().showMessage(f"Current layer: {self.project.current_layer}")

    def _move_selection_to_layer(self, name):
        bids, mids = self._selection()
        if not name or not (bids or mids):
            self.statusBar().showMessage("Select buildings or models first")
            return
        group_tags.put(self.project, bids, mids, name, getattr(self, "edit_context", None))  # a whole group: its own tag
        self._layers_changed(f"{len(bids) + len(mids)} object(s) moved to layer {name}")
        self._sync_model_box()

    def _pick_layer_colour(self):
        name = self._current_layer_item_name()
        layer = self.project.layer(name) if name else None
        if layer is None:
            return
        c = QtWidgets.QColorDialog.getColor(QtGui.QColor(*layer.color), self, f"Colour of layer {name}")
        if c.isValid():
            self.project.set_layer_color(name, (c.red(), c.green(), c.blue()))
            self._layers_changed()

    def _delete_layer(self):
        name = self._current_layer_item_name()
        if not name:
            return
        try:
            self.project.remove_layer(name)
        except ValueError as e:
            return self.error(str(e))
        self._layers_changed(f"Layer {name} deleted (what was on it is on layer 0 now)")

    def _layer_outline_colour(self, layer_name):
        layer = self.project.layer(layer_name) if hasattr(self.project, "layer") else None
        return None if layer is None or layer.name == "0" else tuple(c / 255 for c in layer.color)

    # ---- the scene tree's model rows (gui._refresh_scene_tree calls these)
    def _add_model_tree_items(self, tree, outline):
        for row in outline.get("models", []):
            layer = f" · {row['layer']}" if row.get("layer", "0") != "0" else ""
            lock = " · locked" if row.get("locked") else ""
            it = QtWidgets.QTreeWidgetItem([row["name"], f"{row['triangles']:,} triangles{layer}{lock}"])
            it.setData(0, Qt.UserRole, ("model", row["id"]))
            it.setFlags(it.flags() | Qt.ItemIsEditable | Qt.ItemIsUserCheckable)
            it.setCheckState(0, Qt.Unchecked if row["id"] in self.hidden_models else Qt.Checked)
            it.setToolTip(0, "3D model · double-click to rename · untick to hide")
            for s in row.get("stickers", []):
                c = QtWidgets.QTreeWidgetItem([f"Sticker: {s['name']}", ""])
                c.setData(0, Qt.UserRole, ("sticker", s["index"]))
                c.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                it.addChild(c)
            tree.addTopLevelItem(it)
            it.setSelected(row["id"] in self.selected_models)

    def set_models_locked(self, mids, locked: bool = True) -> int:
        """Lock or Unlock models (an orthophoto, say) from a right-click menu: one undo step."""
        n = self.project.set_model_locked(mids, locked)
        if n:
            self._tree_timer.start()
            if hasattr(self, "_refresh_tray"):
                self._refresh_tray()
            word = "locked: it can't be moved, painted or erased" if locked else "unlocked"
            self.statusBar().showMessage(f"{n} model{'s' if n > 1 else ''} {word} (Ctrl+Z to undo)")
        return n

    def _model_lock_action(self, menu, mids) -> None:
        """'Lock' / 'Unlock' for models *mids* in a right-click menu (Unlock when all of them are locked)."""
        models = [m for m in (self.project.model(int(i)) for i in mids) if m is not None]
        if not models:
            return
        locked = all(m.locked for m in models)
        menu.addAction("Unlock" if locked else "Lock", lambda: self.set_models_locked([m.id for m in models],
                                                                                      not locked))

    def _model_tree_item_changed(self, item, mid) -> None:
        m = self.project.model(mid)
        if m is None:
            return
        visible = item.checkState(0) == Qt.Checked
        if visible == (mid in self.hidden_models):
            self.set_model_hidden(mid, not visible)
            return
        text = item.text(0).strip()
        if text and text != m.name:
            self.project.rename_model(mid, text)
            self._tree_timer.start()
            self._sync_model_box()
            self.statusBar().showMessage(f"Model renamed to {text} (Ctrl+Z to undo)")
