"""Facade from photos in the main window: ☰ Tools → Facade from photos…, the Stickers page's button, or the FACADE
command.

The building is the selected one (or the selected sticker's, or the only one); the first photo goes on the wall
picked in the wall bar or the plan, or else on the wall the 3D view looks at. The window (facade_dialog) shows the
straightened facade and its details; nothing changes until "Put on the wall", which adds every sticker in one Undo
step and turns the view to the wall.
"""
from __future__ import annotations

import numpy as np
from PySide6 import QtWidgets

# facade.py and its window need scipy: they load when the tool is first used, so the window starts without it
PHOTO_FILTER = "Pictures (*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.webp)"


class FacadeTools:
    """Mixin for MainWindow."""

    def facade_target(self) -> tuple:
        """(building id, wall index or None) the facade goes on, or (None, None) when no building is chosen."""
        prj = self.project
        st = self.current_sticker()
        ids = self._selected_building_ids()
        if st is not None and st.building_id is not None:
            bid = st.building_id
        elif len(ids) == 1:
            bid = ids[0]
        elif self.selected_wall is not None:
            bid = self.selected_wall[0]
        elif len(prj.buildings) == 1:
            bid = prj.buildings[0].id
        else:
            return None, None
        b = prj.building(bid)
        if b is None:
            return None, None
        if self.selected_wall is not None and self.selected_wall[0] == bid:
            return bid, self.selected_wall[1]
        return bid, self._wall_facing_the_view(b)

    def _wall_facing_the_view(self, b) -> int | None:
        """The wall of *b* that faces the 3D camera most (None in a plan view, which looks straight down)."""
        from .. import facade as fc

        walls = fc.facade_walls(b)
        if not walls or self.main_view.kind != "3D":
            return None
        cam = self.main_view.renderer.GetActiveCamera()
        look = np.asarray(cam.GetFocalPoint()) - np.asarray(cam.GetPosition())
        flat = look[:2] / max(float(np.hypot(*look[:2])), 1e-9)
        best = min(walls, key=lambda w: float(np.dot(w.point(0.5, 0.5)[1][:2], flat)))
        return best.index if float(np.dot(best.point(0.5, 0.5)[1][:2], flat)) < -0.3 else None

    def open_facade_dialog(self, paths=None, show: bool = True):
        """Ask for photos (when *paths* is None) and show the Facade from photos window. With show=False the window
        is made and returned without being shown (the self-test drives it)."""
        bid, wall = self.facade_target()
        if bid is None:
            self._hint("Facade from photos: select a building first (click it), then try again")
            self.statusBar().showMessage("Select the building the facade goes on")
            return None
        if self.project.building_mesh is None:
            self._hint("Facade from photos: build the 3D blocks first (Model step)")
            return None
        if paths is None and show:
            paths, _ = QtWidgets.QFileDialog.getOpenFileNames(self, "Photos of the facade", "", PHOTO_FILTER)
            if not paths:
                return None
        from .facade_dialog import FacadeDialog

        dlg = FacadeDialog(self.project, bid, wall, paths or (), parent=self)
        self._facade_dialog = dlg
        if not show:
            return dlg
        try:
            if dlg.exec() == QtWidgets.QDialog.Accepted:
                self.apply_facade_dialog(dlg)
        finally:
            self._facade_dialog = None
            dlg.deleteLater()
        return dlg

    def apply_facade_dialog(self, dlg) -> list:
        """Put what the window shows on the model, in one Undo step; returns the new stickers."""
        from .. import facade as fc

        placements = dlg.placements()
        if not placements:
            return []
        try:
            made = fc.apply_facades(self.project, placements, dlg.replace_old)
        except ValueError as e:
            self._hint(str(e))
            self.statusBar().showMessage(str(e))
            return []
        self.render_stickers()
        self._refresh_placed_list()
        first = placements[0].wall
        self.selected_wall = (first.building_id, first.index)
        self._stickers_changed()
        self.focus_wall(first.building_id, first.index)
        self.refresh_steps()
        pictures = sum(1 for st in made if st.backdrop)
        details = len(made) - pictures
        what = ", ".join(t for t in (f"{pictures} facade picture{'s' if pictures != 1 else ''}" if pictures else "",
                                     f"{details} detail{'s' if details != 1 else ''}" if details else "") if t)
        walls = ", ".join(p.wall.name.lower() for p in placements)
        self.statusBar().showMessage(f"On the {walls}: {what} (Ctrl+Z takes it all off)")
        return made

    def _cmd_facade(self):
        self.open_facade_dialog()
