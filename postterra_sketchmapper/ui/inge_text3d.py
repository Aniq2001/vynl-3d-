"""3D Text as IngeTrazo's (a part of the main window, in ui/more_tools.PARTS). Our own code: IngeTrazo is GPL, only
what its tool does on screen was looked at.

* The box (ui/sketchup_tools.Text3DDialog): one line, Font, **Bold** (on), Italic, Height **25 cm**, Extruded **5 cm**
  (0: flat letters); lengths typed as "25cm", "0.3", "10'".
* After OK the letters **follow the mouse** (their outline): on a wall or roof their back lies against it; on open
  ground they **stand up** facing you, their foot on the ground. "Click to place the component (Esc cancels)"; one
  click drops them (one undo step) and Select comes back.
* Right-click a 3D Text: "Edit 3D Text…" (the same box, filled in); unchanged, nothing happens.
"""
from __future__ import annotations

import numpy as np

PREVIEW = "ig_t3d_preview"
HINT = "Click to place the component (Esc cancels)"
SAME = ("text", "family", "bold", "italic", "height", "depth")


class IngeText3D:
    _ig_t3d_rings = None  # the letters' outlines (local x, y), for the settings they were made from

    def _install_inge_text3d(self) -> tuple:
        return [], {}

    def _su_tools_mode_changed(self, mode):
        super()._su_tools_mode_changed(mode)
        self._ig_t3d_off()
        if mode == "text3d":
            self._ig_t3d_rings = None
            self._hint(HINT)
            self.statusBar().showMessage(HINT, 4000)

    # ------------------------------------------------------------------ where the letters go
    def _ig_t3d_place(self, x, y):
        """(position, the face's normal, the screen's right) for the letters at the mouse, or None."""
        if self._in_plan(x, y):
            p = self._ground_point(x, y)
            return None if p is None else (np.asarray(p, float), np.array([0.0, 0.0, 1.0]), np.array([1.0, 0, 0]))
        hit = self._surface_hit(x, y)
        right = np.asarray(self._screen_right(x, y), float)
        if hit is not None:
            pos, n, _two = hit
            return np.asarray(pos, float), np.asarray(n, float), right
        p = self._ground_point(x, y)
        if p is None:
            return None
        dop = np.asarray(self._renderer_at(x, y).GetActiveCamera().GetDirectionOfProjection(), float)
        n = np.array([-dop[0], -dop[1], 0.0])  # open ground: standing up, facing the camera
        n = n / np.linalg.norm(n) if np.linalg.norm(n) > 1e-9 else np.array([0.0, -1.0, 0.0])
        return np.asarray(p, float), n, right

    def _text3d_click(self, x, y) -> bool:
        got = self._ig_t3d_place(x, y)
        if got is None:
            return super()._text3d_click(x, y)
        self._ig_t3d_off()
        m = self.place_3d_text(*got)
        if m is not None:
            self.set_mode("select")
            self._set_selection(set(), {m.id})
            self.plotter.render()
        return m is not None

    # ------------------------------------------------------------------ the letters following the mouse
    def _su_draw_move(self, x, y):
        super()._su_draw_move(x, y)
        if getattr(self, "click_mode", None) != "text3d" or self._drag is not None:
            return
        try:
            got = self._ig_t3d_place(x, y)
        except (AttributeError, IndexError, TypeError, ValueError):
            got = None
        if got is None:
            if PREVIEW in self.plotter.actors:
                self._ig_t3d_off(render=True)
            return
        self._ig_t3d_show(*got)

    def _ig_t3d_outline(self):
        from .. import sketchup_shapes as ss
        from .sketchup_tools import TEXT_DEFAULTS

        if self._ig_t3d_rings is None:
            s = dict(TEXT_DEFAULTS, **(getattr(self, "t3d", None) or {}))
            rings = []
            for poly in ss.text_polygons(s["text"], s["family"], float(s["height"]), s["bold"], s["italic"],
                                         align=s["align"]):
                parts = [poly.exterior, *poly.interiors] if hasattr(poly, "exterior") else [poly]
                rings += [np.asarray(getattr(r, "coords", r), float)[:, :2] for r in parts]
            self._ig_t3d_rings = rings
        return self._ig_t3d_rings

    def _ig_t3d_show(self, pos, normal, screen_right):
        from .. import sketchup_shapes as ss
        from ..gui import lines_mesh
        from .sketchup_tools import text_axes

        rings = self._ig_t3d_outline()
        self.plotter.remove_actor(PREVIEW, render=False)
        if not rings:
            return
        right, up = text_axes(normal, screen_right)
        m = ss.place_matrix(np.asarray(pos, float) + np.cross(right, up) * 0.01, right, up)
        lines = [ss.transform(np.column_stack([r, np.zeros(len(r))]), m) for r in rings if len(r) > 1]
        actor = self.plotter.add_mesh(lines_mesh(lines), color=self.view_style.label_text, line_width=1.5,
                                      name=PREVIEW, pickable=False, reset_camera=False, lighting=False, render=False)
        if hasattr(self, "_pull_line_in_front"):
            self._pull_line_in_front(actor)
        self.plotter.render()

    def _ig_t3d_off(self, render=False):
        if PREVIEW in self.plotter.actors:
            self.plotter.remove_actor(PREVIEW, render=render)

    # ------------------------------------------------------------------ changed later
    def _ext_context_items(self, menu):
        super()._ext_context_items(menu)
        from .. import batch5 as b5

        bids, mids = self._selection()
        if not bids and len(mids) == 1 and b5.text_of(self.project, next(iter(mids))) is not None:
            menu.addSeparator()
            menu.addAction("Edit 3D Text…", lambda: self.edit_3d_text())

    def edit_3d_text(self, settings=None) -> bool:
        from PySide6 import QtWidgets

        from .. import batch5 as b5
        from .sketchup_tools import Text3DDialog

        _bids, mids = self._selection()
        old = b5.text_of(self.project, next(iter(mids))) if settings is None and len(mids) == 1 else None
        if old is not None:  # the box here, so that nothing changed means nothing happens
            dlg = Text3DDialog(self, old)
            dlg.ok_button.setText("Change")
            if dlg.exec() != QtWidgets.QDialog.Accepted:
                return False
            settings = dlg.settings()
            if not settings["text"].strip() or all(settings[k] == old.get(k) for k in SAME):
                return False
        return super().edit_3d_text(settings)
