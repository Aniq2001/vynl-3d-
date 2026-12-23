"""Select a building's roof piece (roofs.py). In Select, a click on a roof picks just the roof: its edges are
highlighted and its type, pitch, ridge height and eaves are written on it. Delete then takes just the roof off (one
undo step; the walls stay as they are)."""
from __future__ import annotations

import numpy as np
from PySide6 import QtCore

from .. import roofs


def roof_label_items(piece) -> list:
    """[(point (3,), text, kind, value)] written on a roof piece while it is selected: its type (kind None), then its
    pitch, ridge height and eaves (a flat roof: its thickness and parapet in place of pitch and ridge; a hand-made
    roof: its height), and its width and length, eaves to eaves. A kind is a size box typed into with a click
    (ui/sizeboxes.py, ui/roofobject.py)."""
    from .. import roof_alone

    spec = piece.spec
    V = np.asarray(piece.solid.vertices, float)
    lo, hi = V.min(axis=0), V.max(axis=0)
    mid = (lo + hi) / 2
    lift = max(1.0, float(np.hypot(*(hi - lo)[:2])) / 15.0)  # clear of a big roof's ridge too: it can be dragged
    out = [(np.array([mid[0], mid[1], hi[2] + 0.6 * lift]), f"{roofs.LABELS.get(spec.kind, spec.kind)} roof", None, 0.0)]
    corner = np.asarray(piece.outline.exterior.coords[0], float)
    eaves = np.array([corner[0], corner[1], piece.eave])
    if not piece.parametric:
        h = roof_alone.height_of(piece)
        out.append((np.array([mid[0], mid[1], hi[2] + 0.2 * lift]), f"height {h:.2f} m", "roof_height", h))
    elif spec.kind == "flat":
        out.append((np.array([mid[0], mid[1], hi[2] + 0.2 * lift]), f"thick {spec.thickness:.2f} m", "roof_height",
                    float(spec.thickness)))
        if spec.parapet:
            out.append((np.array([corner[0], corner[1], hi[2]]), f"parapet {spec.parapet:.2f} m", "roof_parapet",
                        float(spec.parapet)))
    else:
        ridge = piece.ridge_line()
        top = (np.asarray(ridge, float).mean(axis=0) if ridge is not None and len(ridge)
               else np.array([mid[0], mid[1], hi[2]]))
        pitch = piece.pitch_deg()
        if pitch is not None:
            out.append(((eaves + top) / 2, f"pitch {pitch:.0f}°", "roof_pitch", float(pitch)))
        rise = spec.rise if spec.rise is not None else piece.top() - piece.eave
        out.append((top + (0.0, 0.0, 0.3 * lift), f"ridge {rise:.2f} m", "roof_height", float(rise)))
    if piece.parametric:
        out.append((eaves - (0.0, 0.0, 0.3 * (lift - 1.0)), f"eaves {spec.overhang:.2f} m", "roof_eaves",
                    float(spec.overhang or 0.0)))
    size = roof_alone.size_of(piece)
    c, a, b = roof_alone._frame(piece)
    t_a, t_b = (V[:, :2] - c) @ a, (V[:, :2] - c) @ b
    end = c + a * float(t_a.max()) + b * float(t_b.min() + t_b.max()) / 2  # the middle of an end, eaves to eaves
    side = c + b * float(t_b.min()) + a * float(t_a.min() + t_a.max()) / 2  # the middle of a side, end to end
    out.append((np.array([end[0], end[1], piece.eave]), f"width {size['width']:.2f} m", "roof_width", size["width"]))
    out.append((np.array([side[0], side[1], piece.eave]), f"length {size['length']:.2f} m", "roof_length",
                size["length"]))
    return out


def roof_labels(piece) -> list:
    """[(point (3,), text)] written on a roof piece while it is selected (roof_label_items)."""
    return [(p, t) for p, t, _kind, _value in roof_label_items(piece)]


class RoofSelect:
    """The selected roof piece: the window's selected_roof (a building id) while that building is selected."""

    def _init_roof_select(self):
        self.selected_roof = None

    def select_roof(self, bid) -> bool:
        """Select building *bid*'s roof piece (and the building's row). False when it has none."""
        b = self.project.building(int(bid))
        if b is None or b.roof is None:
            return False
        self.selected_roof = b.id  # first, so the redraw for the row shows just the roof
        if list(self._selected_building_ids()) != [b.id]:
            self._select_building(b.id)
        self.selected_roof = b.id
        self.render_outlines()
        if hasattr(self, "_select_tree_from_lists"):
            self._select_tree_from_lists()
        if hasattr(self, "_refresh_sections"):
            self._refresh_sections()
        if hasattr(self, "_outliner_follow"):
            self._outliner_follow()
        if hasattr(self, "_refresh_tray"):
            self._refresh_tray()
        lock = ("locked to its walls" if b.roof.spec.locked else
                "free of its walls (right-click › Lock roof to walls keeps it on them)")  # ui/roofobject.py
        self._hint(" · ".join(t for _p, t in roof_labels(b.roof)) + f" · click a size to type it · {lock} · "
                   "Delete takes the roof off")
        return True

    def selected_roof_building(self):
        """The building whose roof is selected, while that building alone is still selected; else None (and the
        roof selection goes)."""
        bid = self.selected_roof
        if bid is None:
            return None
        b = self.project.building(bid)
        if b is None or b.roof is None or list(self._selected_building_ids()) != [bid]:
            self.selected_roof = None
            return None
        return b

    def _show_roof_note(self) -> None:
        """After a change: what the project noted about a roof (it no longer fits its walls, or other wall edits went
        with a new roof) shows as a hint, once, after the tool's own message."""
        note = getattr(self.project, "last_roof_note", "")
        if not note:
            return
        self.project.last_roof_note = ""

        def show():
            self._hint(note)
            self.statusBar().showMessage(note)

        QtCore.QTimer.singleShot(0, self, show)

    def clear_roof_selection(self):
        if self.selected_roof is None:
            return
        self.selected_roof = None
        self.render_outlines()
        if hasattr(self, "_select_tree_from_lists"):
            self._select_tree_from_lists()
        if hasattr(self, "_refresh_sections"):
            self._refresh_sections()
        if hasattr(self, "_outliner_follow"):
            self._outliner_follow()
        if hasattr(self, "_refresh_tray"):
            self._refresh_tray()

    def delete_selected_roof(self) -> bool:
        """Take the selected roof off (one undo step): its walls stay. False when no roof is selected."""
        b = self.selected_roof_building()
        if b is None:
            return False
        try:
            self.project.delete_roof(b.id)
        except ValueError as e:
            self.statusBar().showMessage(str(e))
            return False
        self.selected_roof = None
        if hasattr(self, "hidden_roof_ids"):
            self.hidden_roof_ids.discard(b.id)
        self._after_model_change(select=[b.id])
        done = f"The roof of building #{b.id} is off; its walls stay (Ctrl+Z to undo)"
        self._hint(done)  # the chip said what Delete would do; now it says what it did
        self.statusBar().showMessage(done)
        return True

    def _render_roof_labels(self, b):
        """The selected roof's type, pitch, ridge height, eaves, width and length, where the wall lengths go for a
        building; its sizes are typed into with a click, as a building's (ui/sizeboxes.py, ui/roofobject.py)."""
        from .sizeboxes import SizeBox

        self.plotter.remove_actor("dims", render=False)
        if hasattr(self, "_close_size_box"):
            self._close_size_box()
        items = roof_label_items(b.roof)
        self._size_boxes = [SizeBox(np.asarray(p, float), kind, -1, float(v), t) for p, t, kind, v in items if kind]
        labels = [(p, t) for p, t, _kind, _v in items]
        vs = self.view_style
        self.plotter.add_point_labels(np.array([p for p, _t in labels]), [t for _p, t in labels], name="dims",
                                      font_size=13, text_color=vs.label_text, shape_color=vs.label_bg,
                                      shape_opacity=0.85, show_points=False, always_visible=True,
                                      reset_camera=False)
