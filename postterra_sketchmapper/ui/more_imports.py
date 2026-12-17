"""What the window does around other programs' files: the IFC import's menu entry and the words after it.

Mixed into gui.MainWindow through ui/more_materials.py. The files themselves come in through the ordinary import
(ui/cadtools.py), so Open, drag and drop and Import 3D model all take them.
"""
from __future__ import annotations


class MoreImports:
    def mt_import_ifc(self, path=None):
        """Import building models (IFC): each wall, slab, window ... as a thing of its own, in a group per storey."""
        for p in [path] if path else self._ask_open_paths("Import building models (IFC)",
                                                          "Building models (*.ifc *.ifczip);;All files (*)"):
            self.import_model_dialog(p)

    def mt_export_usdz(self, path=None):
        """Save the design as a USDZ file (the 3D files phones show in the room); a name typed after the command that
        ends in .usda gives the scene as text, with its pictures in a folder beside it."""
        from ..usd_export import export_usda, export_usdz

        if self._morefiles_nothing():
            return
        if path is None:
            path = self._save_path("Export USDZ", ".usdz", "USDZ (*.usdz)")
            if not path:
                return
        text = str(path).lower().endswith(".usda")
        self._morefiles_save("Export USDZ", ".usda" if text else ".usdz", "USDZ (*.usdz)", path,
                             lambda p: (export_usda if text else export_usdz)(self.project, p),
                             lambda n: f": {n:,} thing{'' if n == 1 else 's'}")

    def _mt_ifc_imported(self, got, path):
        """An IFC file is in the design: show it, and say what came in and what was left out."""
        from ..ifc_import import summary

        self._remember_file(path)
        self._after_model_change()
        self.selected_models = {m.id for m in got.models}
        self._model_selection_changed()
        self.reset_view()
        self.go_to_step(1)
        said = f"Imported '{got.file.name}': {summary(got.file)}"
        if got.joined:
            said += " (so many that each storey's walls, slabs ... are one model)"
        left = got.file.note()
        self.cmd_bar.log(said)
        if left:
            self.cmd_bar.log(left)
        self.statusBar().showMessage(said + (f". {left}" if left else "") + " (Ctrl+Z to undo)")
        self._suggest_compact()
