"""More in the panels that are there: Entity Info's numbers (entity_part.py), Soften / Smooth of what is selected
(soften_part.py), the look of dimensions (dimension_part.py), a component's axes (component_part.py), live quantities and
tidying up (quantities_part.py) and rows of copies that stay editable (rows_part.py).

Mixed into gui.MainWindow through ui/more_tools.py; _install_panel_extras() is its entry point.
"""
from __future__ import annotations

from PySide6 import QtGui

from .component_part import ComponentPart
from .dimension_part import DimensionPart
from .entity_part import EntityPart
from .quantities_part import QuantitiesPart
from .rows_part import RowsPart
from .soften_part import SoftenPart


class PanelExtras(EntityPart, SoftenPart, DimensionPart, ComponentPart, QuantitiesPart, RowsPart):
    def _install_panel_extras(self) -> tuple:
        specs, runs = [], {}

        def command(name, aliases, text, title, fn):
            specs.append((name, aliases, text, title))
            runs[name] = fn

        def item(menu, text, tip, fn, before=None):
            act = QtGui.QAction(text, self, toolTip=tip)
            act.triggered.connect(lambda *_: fn())
            if menu is not None:
                menu.insertAction(before, act) if before is not None else menu.addAction(act)
            return act

        self._px_soft_setup()
        view = next((a.menu() for a in self.main_menu.actions()
                     if a.menu() is not None and a.menu().title().replace("&", "") == "View"), None)
        item(view, "Dimension Style…", "Arrows or ticks, text, unit and colour of the dimensions",
             self.dimension_style_dialog)
        command("dimstyle", "ddim", "How dimensions look: ends, text size, decimals, unit, place and colour. Type them "
                "(DIMSTYLE arrow mm 0 above 16) or leave it empty for the box.", "Dimension Style",
                self._px_dimstyle_typed)
        edit = self._menu_named("Edit")

        def after(*starts):
            """The action behind the last one in the Edit menu that starts with one of *starts* (None: the end)."""
            rows = edit.actions()
            at = max((i for i, a in enumerate(rows) if a.text().startswith(starts)), default=len(rows))
            return rows[at + 1] if at + 1 < len(rows) else None

        item(edit, "Change Axes…", "Another origin or other directions for the selected component; its copies stay put",
             self.change_component_axes_dialog, after("Make Unique", "Component options"))
        command("componentaxes", "changeaxes", "Change the origin and directions of the selected component; the copies "
                "stay where they are. COMPONENTAXES x y z turn, or empty for the box.", "Change Axes",
                self._px_axes_typed)
        item(view, "Live Quantities…", "Counts, areas and volumes in a small window that follows the design",
             self.live_quantities)
        command("livequantities", "quantities", "Counts, areas and volumes in a small window that follows the design.",
                "Live Quantities", self.live_quantities)
        command("purgeall", "", "Take away the components, tags, materials and pictures nothing uses, in one step.",
                "Purge unused, materials too", self.purge_everything)
        command("replacematerial", "swapmaterial", "Put one material in place of another in the whole model: "
                "REPLACEMATERIAL Brick > White paint.", "Replace a material", self._px_replace_material_typed)
        item(edit, "Type of new buildings (IFC)…", "What the buildings you draw from now on are in an IFC file",
             self.new_ifc_type_dialog, after("Element type (IFC)"))
        command("ifcnew", "newelementtype", "Choose what the buildings you draw from now on are in an IFC file: wall, "
                "slab, column … or auto.", "Type of new buildings (IFC)", self._px_ifc_new_typed)
        item(edit, "Purge unused, materials too", "Take away the components, tags, materials and "
             "pictures nothing uses", self.purge_everything)
        item(edit, "Edit This Copy Row…", "Change the number, the distance or the path of the copies of "
             "Copy Along Path or Array", self.edit_copy_row)
        command("editcopies", "copyrow", "Change copies made with Copy Along Path or Array: the number (EDITCOPIES 12), "
                "the distance (EDITCOPIES 2.5m), or empty for the box.", "Edit This Copy Row", self._px_row_typed)
        self._px_ready = True
        return specs, runs

    def _panel_signature(self, key):
        sig = super()._panel_signature(key)
        if key == "soften":  # it shows the selection's own softening
            prj = self.project
            return (*sig, tuple(sorted(self._selected_building_ids())), tuple(sorted(self.selected_models)),
                    self.soften_angle, self._smooth_on(), self.soften_coplanar, prj._rev)
        return sig
