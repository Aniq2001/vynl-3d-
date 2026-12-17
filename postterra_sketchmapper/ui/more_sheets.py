"""More for the drawing sheets (a part of the main window): the menu entries and commands that go straight to them.

File › Drawing sheets tools makes a set of sheets, puts the 3D view or a table on a sheet, sets the title block and
prints. Commands: ``sheets``, ``sheetset``, ``sheet3d``, ``sheettable``, ``sheetnote``, ``sheetprint``. The work is
done by the Drawing sheets window (ui/sheets_window.py), which opens for it.
"""
from __future__ import annotations

from PySide6 import QtGui, QtWidgets

from .. import features

TABLE_WORDS = {"": {"what": "areas", "by": "building"}, "buildings": {"what": "areas", "by": "building"},
               "storeys": {"what": "areas", "by": "storey"}, "rooms": {"what": "areas", "by": "room"},
               "doors": {"what": "openings"}, "windows": {"what": "openings"}, "points": {"what": "points"}}


class MoreSheets:
    """Main window mixin; call _install_more_sheets() once the menus are there."""

    def _install_more_sheets(self) -> tuple:
        if not features.enabled("sheets"):
            return [], {}
        self._more_sheets = True  # the Drawing sheets window shows everything it can do
        file = next((a.menu() for a in self.main_menu.actions()
                     if a.menu() and a.menu().title().replace("&", "") == "File"), None)
        if file is not None:
            sub = QtWidgets.QMenu("Drawing sheets tools", self)
            for text, tip, fn in (
                    ("Make a set of sheets…", "Site plan, floor plans, elevations, sections and tables, numbered and at "
                                              "scales that fit", self.moresheets_set),
                    ("3D view on a sheet", "The model as you see it now, drawn with lines", self.moresheets_3d),
                    ("Title block… (company, logo, client)", "Your own words and logo on every sheet",
                     lambda: self._moresheets_window().edit_title_block()),
                    ("Print the sheets…", "Every sheet at true scale", self.moresheets_print)):
                act = QtGui.QAction(text, self, toolTip=tip)
                act.triggered.connect(lambda *_a, f=fn: f())
                sub.addAction(act)
            acts = file.actions()
            at = next((i for i, a in enumerate(acts) if a.text().startswith("Drawing sheets")), len(acts))
            file.insertMenu(acts[at + 1] if at + 1 < len(acts) else None, sub)
            self._moresheets_menu = sub
        specs = [
            ("sheets", "drawingsheets", "Open the Drawing sheets window.", "Drawing sheets"),
            ("sheetset", "readyset", "Make a set of sheets: site plan, floor plans, elevations, sections and tables. Type "
                                     "a paper size after it (A1, A3 …) to make it straight away.", "Make a set of sheets"),
            ("sheet3d", "", "Put the model as you see it now on a sheet. Type lines, picture, both or perspective after "
                            "it.", "3D view on a sheet"),
            ("sheettable", "schedule", "Put a table on a sheet: type buildings, storeys, rooms, doors or points after "
                                       "it.", "Table on a sheet"),
            ("sheetnote", "", "Write a note on a sheet: type its words after it.", "Note on a sheet"),
            ("sheetprint", "plot", "Print the sheets at true scale.", "Print the sheets"),
        ]
        return specs, {"sheets": lambda _t: self._moresheets_window(), "sheetset": self.moresheets_set,
                       "sheet3d": self.moresheets_3d, "sheettable": self.moresheets_table,
                       "sheetnote": lambda t: self._moresheets_window().add_note(t),
                       "sheetprint": lambda _t: self.moresheets_print()}

    def _moresheets_window(self):
        from . import sheets_window

        return sheets_window.open_sheets_window(self)

    def moresheets_set(self, text: str = ""):
        from ..sheets import model

        paper = str(text).strip().upper()
        if paper and paper not in model.PAPERS:
            self._hint(f"{text.strip()} is not a paper size here. Use {', '.join(model.PAPERS)}.")
            return None
        w = self._moresheets_window()
        return w.add_ready_set(paper=paper) if paper else w.make_set()

    def moresheets_3d(self, text: str = ""):
        words = set(str(text).lower().split())
        bad = words - {"lines", "picture", "both", "perspective", "parallel"}
        if bad:
            self._hint(f"Type lines, picture, both or perspective after sheet3d, not {' '.join(sorted(bad))}.")
            return None
        return self._moresheets_window().add_3d_view(
            draw=next((w for w in ("picture", "both") if w in words), "lines"),
            projection="perspective" if "perspective" in words else "parallel")

    def moresheets_table(self, text: str = ""):
        options = TABLE_WORDS.get(str(text).strip().lower())
        if options is None:
            self._hint("Type buildings, storeys, rooms, doors or points after sheettable.")
            return None
        return self._moresheets_window().add_special("table", dict(options))

    def moresheets_print(self):
        return self._moresheets_window().print_sheets()
