"""MoreLooks, the one window part for: soft shading, watermark, saved looks and colour by tag (View > Looks), Sun study
(View), Shortcut keys (Edit) and Command scripts (Tools). Each is a file of its own: ui/looks_part.py,
ui/sun_study_part.py, ui/keys_part.py and ui/script_parts.py.

Put the class in MainWindow's bases and call :meth:`MoreLooks._install_more_looks` once, at the end of ``__init__``
(after every other part has added its menu entries, so that Shortcut keys knows them all).
"""
from __future__ import annotations

from PySide6 import QtGui, QtWidgets

from . import theme as th
from .keys_part import KeysPart
from .looks_part import LooksPart
from .script_parts import ScriptsPart
from .sun_study_part import SunStudyPart

# (name, "aliases", help, title), as cad.COMMANDS holds them
COMMANDS = (
    ("occlusion", "ao", "Soft shading in corners of the 3D view: on, off, or a strength from 5 to 100.",
     "Soft shading"),
    ("watermark", "wm", "A text in a corner of the 3D view and its pictures; alone: the box with a logo, size and "
                        "corner; off: none.", "Watermark"),
    ("savedlook", "looks", "Use a saved look by name; save and a name: keep the look now; back: the look before.",
     "Saved look"),
    ("colortag", "colourtag", "Draw buildings and models in the colour of their tag: on or off.", "Colour by tag"),
    ("sunstudy", "", "Pictures of the shadows at chosen clock times on one page, as PNG or PDF.", "Sun study"),
    ("mykeys", "", "Change the shortcut keys of the menu commands.", "Shortcut keys"),
    ("script", "", "Write, open, save and play a command script.", "Command scripts"),
    ("recordscript", "", "Start or stop writing down your commands as a script.", "Record a script"),
)


class MoreLooks(LooksPart, SunStudyPart, KeysPart, ScriptsPart):
    """Mixed into MainWindow (see the module text)."""

    def _install_more_looks(self):
        """Add the menu entries. Returns ([(name, aliases, help, title)], {name: function(typed text)})."""
        self._ml_looks_setup()
        view, edit, tools = (self._ml_menu(t) for t in ("View", "Edit", "Tools"))
        looks = QtWidgets.QMenu("Looks", self)
        looks.setToolTipsVisible(True)
        self._ml_looks_menu(looks)
        style = next((a for a in view.actions() if a.menu() is not None and a.text() == "Face style"), None)
        after = None
        if style is not None:
            row = view.actions()
            after = row[row.index(style) + 1] if row.index(style) + 1 < len(row) else None
        view.insertMenu(after, looks) if after is not None else view.addMenu(looks)
        study = QtGui.QAction("Sun study…", self, toolTip="Pictures of the shadows at chosen clock times, on one page")
        study.triggered.connect(lambda *_: self.sun_study())
        view.insertAction(after, study) if after is not None else view.addAction(study)
        keys = QtGui.QAction("Shortcut keys…", self, toolTip="See, change and reset the key of every menu command")
        keys.triggered.connect(self.open_own_keys)
        edit.addSeparator()
        edit.addAction(keys)
        scripts = QtWidgets.QMenu("Command scripts", self)
        scripts.setToolTipsVisible(True)
        self._ml_scripts_menu(scripts)
        tools.addMenu(scripts)
        th.round_menu(looks)
        th.round_menu(scripts)
        self._ml_commands = {
            "occlusion": self._ml_cmd_occlusion, "watermark": self._ml_cmd_watermark,
            "savedlook": self._ml_cmd_savedlook, "colortag": self._ml_cmd_colortag, "sunstudy": self.sun_study,
            "mykeys": self.open_own_keys, "script": self._ml_cmd_script, "recordscript": self._ml_cmd_recordscript}
        self._ml_aliases = {a: name for name, aliases, _h, _t in COMMANDS for a in aliases.split()}
        self._ml_keys_setup()
        return list(COMMANDS), dict(self._ml_commands)

    def _ml_menu(self, title) -> QtWidgets.QMenu:
        for act in self.main_menu.actions():
            if act.menu() is not None and act.text().replace("&", "") == title:
                return act.menu()
        return self.main_menu.addMenu(title)
