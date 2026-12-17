"""Skyline 3DML (.3dml) in the window: Map -> Import Skyline 3DML..., and .3dml files opened or dropped.

The work is in skyline3dml.py, through Skyline's own converter (TerraExplorer Pro). Saving is with the other map
formats: Map -> Export for maps, the Export window and File -> Save as (MapTools.export_map). The converter turns the
whole model before anything comes in (minutes for a big PhotoMesh model): that runs on a helper thread, so the window
stays free, and the model then comes in at the most detailed level that fits (see slpk_import).

A window part (mixin) like CadTools: it uses the window's project, run_task, error, open_many, _ask_open_paths,
new_h and the scene layer import's _geo_imported.
"""
from __future__ import annotations

from pathlib import Path

from .. import skyline3dml

SKYLINE_FILTER = "Skyline 3D mesh layer (*.3dml);;All files (*)"
BIG_3DML = 1 << 30  # bytes: from here the busy note says it takes minutes


class SkylineTools:
    def import_3dml_dialog(self):
        """Pick Skyline 3DML files to bring in at their real place (needs TerraExplorer Pro's converter)."""
        ok, why = skyline3dml.status()
        if not ok:
            return self.error(why)
        paths = self._ask_open_paths("Import Skyline 3DML", SKYLINE_FILTER)
        if paths:
            self.open_many(paths, self.import_3dml_file)

    def import_3dml_file(self, path):
        """Bring in a Skyline 3DML at its real place: read through Skyline's converter on a helper thread, then
        placed as one undo step (the scene layer package import's placing and report)."""
        if self.is_presenting:
            self.leave_present()
        self.cancel_command(quiet=True)
        prj = self.project
        path = str(path)
        name = Path(path).name
        height = float(self.new_h.value()) or 6.0

        def place(content):
            try:
                r = prj.import_geo(path, height, content=content)
            except ValueError as e:
                return self.error(str(e))
            self._geo_imported(r, path)

        size = Path(path).stat().st_size if Path(path).is_file() else 0
        label = f"Importing {name} through Skyline's converter…"
        if size >= BIG_3DML:
            label = f"Importing {name} ({size / 2 ** 30:.1f} GB) through Skyline's converter: this takes minutes…"
        self.run_task(label, lambda: prj.read_geo(path), place)
