"""The Soften / Smooth panel for what is selected, and "Soften coplanar" (soft_look.py has the rules): the panel's
extra rows, and the lines and the shading of buildings with a softening of their own. A part of PanelExtras."""
from __future__ import annotations

import numpy as np
from PySide6 import QtWidgets

from .. import smooth_mesh, soft_look
from .edge_blocks import EdgeBlocks

SMOOTH_MOST = 400_000  # triangles: more than this stay flat (worked out at every redraw)


class OwnEdgeBlocks(EdgeBlocks):
    """EdgeBlocks that make a building's lines again when its own softening changed."""

    def __init__(self, win):
        super().__init__()
        self._win, self._own = win, {}

    def get(self, b, solid, soft, lines) -> tuple:
        own = self._win._px_line_look(b.id)
        if self._own.get(b.id) != own:
            self._kept.pop(b.id, None)
            self._own[b.id] = own
        return super().get(b, solid, soft, lines)


class SoftenPart:
    soften_coplanar = False  # the whole view: lines across a flat face are not drawn
    _px_flat = False  # while lines are made: for this thing
    _px_soft_fill = False  # the panel is being filled in
    _px_soft_row = None

    def _px_soft_setup(self):
        self._edge_blocks = OwnEdgeBlocks(self)
        usual = self._outline_polylines  # gui's own: wrapped on this window (see ui/looks_part.py)
        self._outline_polylines = lambda buildings: self._px_outline_lines(usual, buildings)

    # ---- the panel
    def _tray_soften(self, lay):
        super()._tray_soften(lay)
        at = lay.indexOf(self.smooth_box) + 1
        self.coplanar_box = QtWidgets.QCheckBox("Soften coplanar")
        self.coplanar_box.setToolTip("Also hide the lines drawn across a flat face")
        self.coplanar_box.toggled.connect(lambda *_: self._soften_changed())
        lay.insertWidget(at, self.coplanar_box)
        self.soft_for = QtWidgets.QLabel()
        self.soft_for.setWordWrap(True)
        lay.insertWidget(at + 1, self.soft_for)
        self.soft_back = QtWidgets.QPushButton("As the rest of the design")
        self.soft_back.setToolTip("Take the selection's own softening away")
        self.soft_back.clicked.connect(lambda *_: self.soften_selection(None))
        lay.insertWidget(at + 2, self.soft_back)

    def _px_soft_things(self) -> tuple:
        return soft_look.can_soften(self.project, *self._selection())

    def _fill_soften(self):
        """The panel shows the selection's own softening, or the view's."""
        prj = self.project
        bids, mids = self._px_soft_things()
        n = len(bids) + len(mids)
        looks = [soft_look.of(prj, "b", i) for i in bids] + [soft_look.of(prj, "m", i) for i in mids]
        own = next((e for e in looks if e is not None), None)
        shown = own or {"angle": self.soften_angle, "smooth": self._smooth_on(), "coplanar": self.soften_coplanar}
        self._px_soft_fill = True
        try:
            self.soft_slider.setValue(int(round(shown["angle"])))
            self.soft_label.setText(f"{shown['angle']:.0f}°")
            self.smooth_box.setChecked(shown["smooth"])
            self.coplanar_box.setChecked(shown["coplanar"])
        finally:
            self._px_soft_fill = False
        self.soft_for.setText("Nothing is selected: this changes the whole view." if not n else
                              f"This changes the {'selected thing' if n == 1 else f'{n:,} selected things'} only.")
        self.soft_back.setVisible(own is not None)

    def _soften_changed(self):
        if self._px_soft_fill:
            return
        angle, smooth, flat = self.soft_slider.value(), self.smooth_box.isChecked(), self.coplanar_box.isChecked()
        if any(self._px_soft_things()):
            self.soften_selection(angle, smooth, flat)
            return
        self.soften_coplanar = flat
        super()._soften_changed()
        self.render_outlines()  # the buildings' lines follow the angle too

    def soften_selection(self, angle, smooth: bool = True, coplanar: bool = False) -> bool:
        """Give the selected things a softening of their own (None: as the rest of the design), one undo step."""
        prj = self.project
        bids, mids = self._selection()
        try:
            n = soft_look.put(prj, bids, mids, angle, smooth, coplanar)
        except ValueError as e:
            self._hint(str(e))
            return False
        if not n:
            return False
        chosen = prj.groups_within(bids, mids)
        done = set()
        for gid in reversed(chosen):  # every copy of a component looks the same
            name = prj.group(gid).definition if prj.group(gid) is not None else ""
            if name and name not in done:
                done.add(name)
                prj.sync_definition(gid)
        self._after_model_change(select=[i for i in bids if prj.building(i) is not None])
        self._hint("As the rest of the design" if angle is None else
                   f"Softened {n:,} thing{'s' if n != 1 else ''} up to {float(angle):g}° · Ctrl+Z to undo")
        return True

    # ---- the lines of buildings
    def _px_line_look(self, bid) -> tuple:
        """(angle or None: the view's, whether lines across flat faces are hidden) for building *bid*'s lines."""
        own = soft_look.of(self.project, "b", bid)
        return (None, self.soften_coplanar) if own is None else (own["angle"], own["coplanar"])

    def _px_outline_lines(self, usual, buildings) -> list:
        looks = [self._px_line_look(b.id) for b in buildings]
        if all(k == (None, False) for k in looks):
            return usual(buildings)
        lines, angle = [], self.soften_angle
        try:
            for b, (own, flat) in zip(buildings, looks):
                self.soften_angle, self._px_flat = angle if own is None else own, flat
                lines += usual([b])
        finally:
            self.soften_angle, self._px_flat = angle, False
        return lines

    def _solid_outline(self, solid, soft: float) -> list:
        if not self._px_flat:
            return super()._solid_outline(solid, soft)
        kept = self.__dict__.setdefault("_px_flat_solids", {})
        hit = kept.get(id(solid))
        if hit is None or hit[0] is not solid:
            if len(kept) > 2000:
                kept.clear()
            hit = kept[id(solid)] = (solid, soft_look.flat_marks(solid))
        return super()._solid_outline(hit[1], soft)

    # ---- the shading of buildings
    def _sketch_after_render(self):
        if self.__dict__.get("_px_ready"):
            self._px_draw_smooth()
        super()._sketch_after_render()

    def _px_draw_smooth(self):
        """Buildings with a softening of their own: shaded round up to their angle, or flat when that is asked."""
        prj, view = self.project, self._smooth_on()
        own = {b.id: e for b in prj.buildings if (e := soft_look.of(prj, "b", b.id)) is not None}
        if not any(e["smooth"] or view for e in own.values()):
            return
        from ..gui import poly_mesh

        rows = [(a, o) for a, o in zip(self.model_actors, self.model_objs)
                if getattr(o, "building_ids", None) is not None and len(o.faces)
                and np.isin(o.building_ids, list(own)).any()]
        if not rows or sum(len(o.faces) for _a, o in rows) > SMOOTH_MOST:
            return
        T = np.concatenate([np.asarray(o.vertices, float)[np.asarray(o.faces, np.int64)] for _a, o in rows])
        who = np.concatenate([np.asarray(o.building_ids) for _a, o in rows])
        n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)
        normals = np.repeat(n[:, None], 3, axis=1)
        for bid in np.unique(who).tolist():
            e = own.get(bid)
            angle = (self.soften_angle if view else None) if e is None else (e["angle"] if e["smooth"] else None)
            if angle is None:
                continue
            on = np.flatnonzero(who == bid)
            tri = np.arange(3 * len(on)).reshape(-1, 3)
            normals[on] = smooth_mesh.soft_mesh(T[on].reshape(-1, 3), tri, None, angle)[3].reshape(-1, 3, 3)
        at = 0
        for actor, o in rows:
            k = np.asarray(o.faces, np.int64).reshape(-1)
            m = len(o.faces)
            mesh = poly_mesh(T[at:at + m].reshape(-1, 3), np.arange(3 * m).reshape(-1, 3),
                             None if o.uv is None or o.image is None else np.asarray(o.uv)[k])
            mesh.point_data.active_normals = normals[at:at + m].reshape(-1, 3).astype(np.float32)
            at += m
            actor.GetMapper().SetInputData(mesh)
            actor.GetProperty().SetInterpolationToPhong()
