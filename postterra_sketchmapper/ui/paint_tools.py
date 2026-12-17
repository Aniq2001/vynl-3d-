"""☰ Tools › Materials and pictures › Paint on a surface…: a part of ui/more_materials.py."""
from __future__ import annotations

import numpy as np

from .. import surface_paint as sp
from .paint_box import PaintBox

MOST = 400  # surfaces in the list (a shaped building can have thousands of faces): the biggest


class PaintTools:
    """Main window mixin: the sf_* methods."""

    def _sf_install(self, item, command, sub) -> None:
        item(sub, "Paint on a surface…", "Paint by hand with a brush on a face of the selected building, the selected "
             "sticker or a model's picture, or move, turn and size the picture on it", lambda: self.sf_paint())
        command("surfacepaint", "brushpaint", "Paint by hand on a face of the selected building, the selected sticker "
                "or a model's picture.", "Paint on a surface", lambda a="": self.sf_paint())

    def sf_surfaces(self) -> list:
        """[(label, loader)] of what can be painted in the selection; the face one sees best comes first."""
        prj, out = self.project, []
        st = self.current_sticker()
        if st is not None:
            k = next(i for i, x in enumerate(prj.stickers) if x is st)
            out.append((f"Sticker: {st.name or k + 1}", lambda: sp.sticker_surface(prj, k)))
        cam = self.plotter.camera
        look = np.subtract(cam.focal_point, cam.position)
        look = look / (np.linalg.norm(look) or 1.0)
        bids = list(self._selected_building_ids())
        rows = []
        for bid in bids:
            name = f"{prj.building(bid).name or f'Building {bid}'}: " if len(bids) > 1 else ""
            rows += [(-float(np.dot(n, look)) * area, area, name + label, bid, key)
                     for label, key, n, area in sp.face_list(prj, bid)]
        rows = sorted(rows, key=lambda r: -r[1])[:MOST]
        for _see, _a, label, bid, key in sorted(rows, key=lambda r: -r[0]):
            out.append((label, lambda b=bid, k=key: sp.face_surface(prj, b, k)))
        for mid in sorted(self.selected_models):
            m = prj.model(mid)
            for k in (sp.parts_with_pictures(m) if m is not None else [])[:MOST]:
                out.append((f"{m.name}: part {k + 1}", lambda i=mid, j=k: sp.part_surface(prj, i, j)))
        return out

    def _sf_put(self, surface, image, uv) -> None:
        surface.put(self.project, image, uv)
        self._after_model_change()
        if surface.kind == "sticker":
            self._refresh_placed_list(select=surface.target[0])
        self._mt_say(f"Painted on {surface.label} (Ctrl+Z to undo)")

    def sf_paint(self) -> bool:
        rows = self.sf_surfaces()
        if not rows:
            self._hint("Select a building, a sticker or a model with a picture first"
                       if not self.selected_models else "This model has no picture yet: paint it with a material first")
            return False
        return bool(PaintBox(self, rows, self._sf_put).exec())
