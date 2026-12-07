"""Ornament from a photo in the main window: ☰ Tools › Ornament from a photo…, the Designs panel's "From a photo…"
button, or the ORNAMENT command.

The window (ornament_dialog) traces the photo and shows the clean piece; "Place it" starts the "ornament" click
mode with a cyan ghost under the mouse: a wall click pushes it into the wall (or hangs it on it), a ground click
stands it up. Ctrl+click keeps the tool for another copy (copies share one component); Esc cancels; each
placement is one undo step (ornament.place).
"""
from __future__ import annotations

import numpy as np
from PySide6 import QtWidgets

# ornament.py and its window need scipy: they load when the tool is first used, so the window starts without it
PHOTO_FILTER = "Pictures (*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.webp)"


class OrnamentTools:
    """Mixin for MainWindow."""

    # ------------------------------------------------------------------ the window
    def open_ornament_dialog(self, path=None, show: bool = True):
        """Ask for a photo (when *path* is None) and show the Ornament from a photo window; "Place it" starts
        placing. *path* may also be an RGB array. With show=False the window is made and returned unshown (tests
        and the self-test drive it)."""
        if self.is_presenting:
            return None
        if path is None and show:
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "A photo of the ornament (rose window, grille, "
                                                                  "carved panel, railing)", "", PHOTO_FILTER)
            if not path:
                return None
        from .ornament_dialog import OrnamentDialog

        dlg = OrnamentDialog(parent=self, textured=self._design_textured())
        if path is not None:
            dlg.set_photo(path)
        self._ornament_dialog = dlg
        if not show:
            return dlg
        try:
            if dlg.exec() == QtWidgets.QDialog.Accepted and dlg.trace is not None:
                self.start_ornament(dlg.trace, dlg.settings())
        finally:
            self._ornament_dialog = None
            dlg.deleteLater()
        return dlg

    def _cmd_ornament(self):
        self.open_ornament_dialog()

    # ------------------------------------------------------------------ the click mode
    def start_ornament(self, trace, settings: dict) -> bool:
        """The next click places the traced piece (settings: place, size, thickness, glass, textured)."""
        if self.is_presenting or trace is None:
            return False
        self.set_mode("ornament")
        self._ornament = (trace, dict(settings))
        self._ornament_hint()
        return True

    def _ornament_now(self):
        """(trace, settings) while placing an ornament, else None."""
        orn = getattr(self, "_ornament", None)
        return orn if orn is not None and self.click_mode == "ornament" else None

    def _ornament_hint(self):
        from .. import ornament as on

        now = self._ornament_now()
        if now is None:
            return
        tr, st = now
        L = on.layout(tr, st["size"], st["thickness"], st["place"])
        name, size = tr.name.lower(), f"{L.width:.2f} × {L.height:.2f} m"
        text = {"wall": f"Click a wall to push in the {name} ({size}, {L.depth:.2f} m deep): centred where you click",
                "facade": f"Click a wall to hang the {name} on it ({size}): centred where you click",
                "ground": f"Click the ground or a floor to stand the {name} there ({size})"}[st["place"]]
        self._hint(text + " · Ctrl+click places more · Esc cancels")

    def _ornament_ghost(self, x, y):
        """(lines, label point, label) of the piece under the mouse, or None."""
        from .. import ornament as on

        now = self._ornament_now()
        if now is None:
            return None
        tr, st = now
        if st["place"] == "ground":
            p = self._design_ground_point(x, y)
            if p is None:
                return None
            shape = on.outline(tr, st["size"])
            pts = np.column_stack([shape[:, 0] + p[0], np.full(len(shape), p[1]), shape[:, 1] + p[2] + 0.02])
            loop = np.vstack([pts, pts[:1]])
            return [loop], loop[:-1].mean(axis=0), tr.name
        fd = self._face_under(x, y)
        if fd is None:
            return None
        try:
            axes, shape = on.wall_axes(self.project, tr, st["size"], fd["bid"], fd["pos"], fd["normal"], st["place"])
        except ValueError:
            return None
        world = axes[:3, 3] + np.outer(shape[:, 0], axes[:3, 0]) + np.outer(shape[:, 1], axes[:3, 2])
        world = world - axes[:3, 1] * 0.03  # just in front of the wall
        loop = np.vstack([world, world[:1]])
        return [loop], loop[:-1].mean(axis=0), f"{tr.name} · {st['size']:g} m"

    def _ornament_mouse_move(self, x, y):
        if self._ornament_now() is None:
            return
        self._last_mouse = (x, y)
        ghost = self._ornament_ghost(x, y)
        if ghost is None:
            for name in ("preview", "preview_label"):
                self.plotter.remove_actor(name, render=False)
            self.plotter.render()
            return
        lines, at, label = ghost
        self._show_preview(lines, [at], [label])

    def _ornament_click(self, x, y, ctrl=False) -> bool:
        now = self._ornament_now()
        if now is None:
            return False
        tr, st = now
        try:
            if st["place"] == "ground":
                p = self._design_ground_point(x, y)
                if p is None:
                    self._hint(f"Click the ground or a floor for the {tr.name.lower()}")
                    return False
                return self.place_ornament(position=p, keep=ctrl)
            fd = self._face_under(x, y)
            if fd is None:
                self._hint(f"Click a wall of a building for the {tr.name.lower()}")
                return False
            return self.place_ornament(bid=fd["bid"], point=fd["pos"], normal=fd["normal"], keep=ctrl)
        except ValueError as e:
            self._hint(str(e))
            return False

    def place_ornament(self, bid=None, point=None, normal=None, position=None, keep: bool = False) -> bool:
        """Put the traced piece in the model (one undo step): on building *bid*'s wall at *point* facing *normal*,
        or at *position* on the ground. *keep*: stay in the tool for another copy; otherwise back to Select with the
        new copy selected. Raises ValueError when it can't go there."""
        from .. import ornament as on

        now = self._ornament_now()
        if now is None:
            raise ValueError("Pick a photo first: ☰ Tools › Ornament from a photo…")
        tr, st = now
        g, b = on.place(self.project, tr, st["place"], st["size"], st["thickness"], st["glass"], st["textured"],
                        bid=bid, point=point, normal=normal, position=position)
        L = on.layout(tr, st["size"], st["thickness"], st["place"])
        if st["place"] == "wall":
            done = f"{tr.name} pushed {L.depth:.2f} m into the wall of building #{b.id}"
        elif st["place"] == "facade":
            done = f"{tr.name} hung on the wall of building #{bid}"
        else:
            done = f"{tr.name} stood up"
        if not keep:
            self.set_mode("select")
            self._ornament = None
        self._after_model_change()
        self.select_group(g.id)
        self._hint(done + " · Ctrl+Z takes it back" + (" · click to place another copy" if keep
                                                        else " · Move with Ctrl copies it"))
        return True
