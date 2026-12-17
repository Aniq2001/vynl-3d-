"""Materials, pictures, other programs' files and component options: the menu entries and typed commands of
ui/material_tools.py (materials, RAL colours).

Mixed into gui.MainWindow through ui/more_tools.py; _install_more_materials() is its entry point.
"""
from __future__ import annotations

from PySide6 import QtGui, QtWidgets

from .material_tools import MaterialTools
from .more_imports import MoreImports
from .option_tools import OptionTools
from .paint_tools import PaintTools
from .picture_tools import PictureTools


class MoreMaterials(MaterialTools, MoreImports, OptionTools, PictureTools, PaintTools):
    def _install_more_materials(self) -> tuple:
        menus = {a.menu().title().replace("&", ""): a.menu() for a in self.main_menu.actions() if a.menu()}
        tools = menus.get("Tools")
        sub = self.materials_menu = QtWidgets.QMenu("Materials and pictures", self)
        sub.setToolTipsVisible(True)
        if tools is not None:
            tools.addMenu(sub)
        specs, runs = [], {}

        def item(menu, text, tip, fn, before=None):
            act = QtGui.QAction(text, self, toolTip=tip)
            act.triggered.connect(lambda *_: fn())
            menu.insertAction(before, act) if before is not None else menu.addAction(act)
            return act

        def command(name, aliases, text, title, fn):
            specs.append((name, aliases, text, title))
            runs[name] = fn

        item(sub, "Materials in the model…", "Every colour and picture used: rename, change, select, replace",
             self.mt_open)
        item(sub, "RAL or typed colour…", "Paint with a RAL Classic colour, or type #A1B2C3 or 161, 178, 195",
             self.mt_colour)
        command("materials", "matlist", "List the materials in the model: rename, change everywhere, select, replace, "
                                        "delete unused, load and save collections.", "Materials in the model",
                self.mt_open)
        command("ral", "ralcolour", "Paint with a RAL Classic colour (approximate on the screen): type its number or "
                                    "name, or a colour as #A1B2C3 or 161, 178, 195.", "RAL or typed colour",
                self.mt_colour)
        command("materialsave", "", "Save all materials as a collection file.", "Save material collection",
                lambda a="": self.mt_save(_path(a)))
        command("materialload", "", "Add the materials of a collection file.", "Load material collection",
                lambda a="": self.mt_load(_path(a)))
        command("purgematerials", "", "Delete the materials nothing uses.", "Delete unused materials",
                lambda a="": self.mt_delete_unused())
        self._install_more_parts(item, command, menus, sub)
        return specs, runs

    def _install_more_parts(self, item, command, menus, sub) -> None:
        file = menus.get("File")
        if file is not None:
            rows = file.actions()
            at = next((k for k, a in enumerate(rows) if a.text().startswith("Import 3D model")), None)
            item(file, "Import building model (IFC)…", "Walls, slabs, roofs, windows ... of a BIM program's file, "
                 "each a thing of its own in a group for its storey", self.mt_import_ifc,
                 rows[at + 1] if at is not None and at + 1 < len(rows) else None)
        command("ifcin", "ifcimport", "Import a building model (IFC): walls, slabs, windows ... as things of their own.",
                "Import building model (IFC)", lambda a="": self.mt_import_ifc(_path(a)))
        others = getattr(self, "_morefiles_menu", None)  # File > Export other formats (ui/more_files.py)
        if others is not None:
            sep = next((a for a in others.actions() if a.isSeparator()), None)
            item(others, "USDZ… (view in the room on a phone)", "One file with the pictures in it, for phones and AR "
                 "glasses", self.mt_export_usdz, sep)
        command("usdz", "exportusdz", "Save the design as a USDZ file, to see it in the room on a phone.", "Export USDZ",
                lambda a="": self.mt_export_usdz(_path(a)))
        self._ps_install(item, command, sub)
        self._sf_install(item, command, sub)
        self._co_install()
        edit = menus.get("Edit")
        if edit is not None:
            rows = edit.actions()
            at = next((k for k, a in enumerate(rows) if a.text() == "Make Unique"), len(rows))
            before = rows[at + 1] if at + 1 < len(rows) else None
            item(edit, "Component options…", "Fill in this copy's options: its width, how many posts, its colour ...",
                 lambda: self.co_options(), before)
            item(edit, "Set up component options…", "Choose what can differ from copy to copy of this component, with "
                 "small formulas", lambda: self.co_setup(), before)
        command("compoptions", "copyoptions", "Fill in the options of the selected component copies. Type them after it "
                "(width=1.2 m, posts=4) or leave it empty for the box.", "Component options", self._co_typed)
        command("compsetup", "optionsetup", "Set up which options the selected component has and what they do.",
                "Set up component options", lambda a="": self.co_setup())


def _path(arg) -> str | None:
    """A file name typed after a command, without the quotes Windows puts round a copied path."""
    return str(arg or "").strip().strip('"').strip() or None
