"""☰ Tools › Materials and pictures: the materials of the design in one list (rename, change everywhere, select, replace,
delete unused, collections), RAL Classic and typed colours. The work is done in materials.py and ral_colours.py; the
windows are in material_boxes.py.

A part of ui/more_materials.py, which puts it in the menu.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6 import QtCore, QtWidgets

from .. import materials as mats
from .. import ral_colours as ral
from .material_boxes import ColourBox, EditMaterialBox, MaterialsWindow, PickMaterialBox

COLLECTIONS = f"Material collections (*{mats.COLLECTION_EXT});;All files (*)"


def _n(n: int, word: str) -> str:
    return f"{n:,} {word}{'' if n == 1 else 's'}"


class MaterialTools:
    """Main window mixin: the mt_* methods."""

    def _mt_say(self, text: str) -> None:
        self.cmd_bar.log(text)
        self.statusBar().showMessage(text)

    def mt_open(self, arg: str = "") -> None:
        """The list of the design's materials; *arg*: pick the one with this name in it."""
        win = getattr(self, "_mt_window", None)
        if win is None:
            win = self._mt_window = MaterialsWindow(self)
            self._mt_watch = QtCore.QTimer(win, interval=700, timeout=self._mt_follow)
        hit = mats.find(self.project, arg) if arg else None
        win.refresh([hit.key] if hit is not None else None)
        self._mt_seen = (id(self.project), self.project._rev)
        self._mt_watch.start()
        win.show()
        win.raise_()
        if arg and hit is None:
            self.error(f"There is no material called “{arg}” in the design.")

    def _mt_follow(self) -> None:
        """The open list follows what is painted, undone or opened meanwhile."""
        win = self._mt_window
        if not win.isVisible():
            self._mt_watch.stop()
            return self._mt_highlight({})
        now = (id(self.project), self.project._rev)
        if now != self._mt_seen:
            self._mt_seen = now
            self._mt_highlight({})
            win.refresh()

    def _mt_changed(self, text: str, select=None) -> None:
        self._mt_highlight({})
        self._after_model_change()
        win = getattr(self, "_mt_window", None)
        if win is not None and win.isVisible():
            self._mt_seen = (id(self.project), self.project._rev)
            win.refresh(select)
        self._mt_say(text)

    def _mt_picked(self, key=None):
        """The Material asked for: by *key*, else the one picked in the list."""
        if key is None:
            win = getattr(self, "_mt_window", None)
            picked = win.picked() if win is not None else []
            key = picked[0] if len(picked) == 1 else None
        m = mats.material(self.project, key) if key is not None else None
        if m is None:
            self.error("Pick one material in the list first.")
        return m

    # ------------------------------------------------------------------ what the buttons do
    def mt_edit(self, key=None, **values) -> None:
        """Change a material everywhere (one undo step). With *values* no window opens."""
        m = self._mt_picked(key)
        if m is None:
            return
        if not values:
            dlg = EditMaterialBox(self._mt_window if getattr(self, "_mt_window", None) is not None else self, m)
            if dlg.exec() != QtWidgets.QDialog.Accepted:
                return
            values = dlg.values()
            if m.from_map:
                values = {k: v for k, v in values.items() if k == "tile"}
        try:
            new, n = mats.edit(self.project, m.key, **values)
        except ValueError as e:
            return self.error(str(e))
        if new == m.key and n == 0:
            return
        name = mats.material(self.project, new)
        self._mt_changed(f"Changed the material {name.name if name is not None else m.name}: {_n(n, 'face')} "
                         "(Ctrl+Z to undo)", [new])

    def mt_paint_with(self, key=None) -> None:
        m = self._mt_picked(key)
        if m is None:
            return
        self._paint_projected_active = False
        self._active_user_material_key = None
        self._set_material(m.name, None if m.from_map else m.image, tile=m.tile)
        self.set_mode("paint")
        self._mt_say(f"Painting with {m.name}: click a wall, a roof or a model")

    def mt_select(self, keys=None) -> None:
        """Select everything with the picked materials and light up the faces that have them."""
        if keys is None:
            keys = self._mt_window.picked() if getattr(self, "_mt_window", None) is not None else []
        rows = [m for m in mats.materials_in(self.project) if m.key in set(keys)]
        if not rows:
            return self.error("Pick a material in the list first.")
        hb, hm = self._hidden_now()[:2]
        bids = {b for m in rows for b in m.buildings} - set(hb)
        mids = {i for m in rows for i in m.models} - set(hm)
        self._set_selection(bids, mids)
        faces = {}
        for m in rows:
            for b, fks in m.buildings.items():
                if b in bids:
                    faces.setdefault(("building", b), set()).update(fks)
            for i, parts in m.models.items():
                if i in mids:
                    faces.setdefault(("model", i), set()).update(parts)
        self._mt_highlight(faces)
        n = sum(len(v) for v in faces.values())
        things = _n(len(bids), "building") + " and " + _n(len(mids), "model")
        self._mt_say(f"{_n(n, 'face')} on {things} " + ("have" if n != 1 else "has") + " "
                     + ", ".join(m.name for m in rows[:3]) + (" …" if len(rows) > 3 else ""))

    def _mt_highlight(self, faces: dict) -> None:
        """Light up faces: {("building", id): face keys, ("model", id): part numbers}; {} puts it out."""
        import pyvista as pv

        plotter = self.plotter
        if "mt_faces" in plotter.actors:
            plotter.remove_actor("mt_faces", render=not faces)
        if not faces:
            return
        V, F, at = [], [], 0
        bm = self.project.building_mesh
        for (kind, iid), which in faces.items():
            if kind == "building" and bm is not None and bm.face_keys is not None:
                sel = bm.faces[(bm.building_ids == iid) & np.isin(bm.face_keys.astype(str), list(which))]
                rows = [(bm.vertices, sel)]
            elif kind == "model" and self.project.model(iid) is not None:
                rows = [(w[1], w[2]) for i, w in enumerate(self.project.model(iid).world_parts()) if i in which]
            else:
                rows = []
            for v, f in rows:
                if len(f):
                    used, inv = np.unique(np.asarray(f), return_inverse=True)
                    V.append(np.asarray(v, float)[used])
                    F.append(inv.reshape(-1, 3) + at)
                    at += len(used)
        if not V:
            return
        tri = np.vstack(F)
        mesh = pv.PolyData(np.vstack(V), np.column_stack([np.full(len(tri), 3), tri]).ravel())
        colour = getattr(getattr(self, "view_style", None), "highlight", "#e8590c")
        actor = plotter.add_mesh(mesh, color=colour, opacity=0.45, name="mt_faces", pickable=False,
                                 reset_camera=False, lighting=False)
        mapper = actor.GetMapper()  # drawn over the face it lies on
        mapper.SetResolveCoincidentTopologyToPolygonOffset()
        mapper.SetRelativeCoincidentTopologyPolygonOffsetParameters(-2.0, -2.0)

    def mt_replace(self, key=None, other=None) -> None:
        m = self._mt_picked(key)
        if m is None:
            return
        if other is None:
            rows = [x for x in mats.materials_in(self.project) if x.key != m.key]
            if not rows:
                return self.error("There is no other material in the design. Add one with New… or RAL colour… first.")
            dlg = PickMaterialBox(self._mt_window, "Replace a material", f"Put this one wherever “{m.name}” is:", rows)
            if dlg.exec() != QtWidgets.QDialog.Accepted or dlg.choice() is None:
                return
            other = dlg.choice()
        try:
            n = mats.put_in_place(self.project, m.key, other)
        except ValueError as e:
            return self.error(str(e))
        self._mt_changed(f"Replaced {m.name} on {_n(n, 'face')} (Ctrl+Z to undo)")

    def mt_new(self, name=None, image=None, tile=(1.0, 1.0)) -> None:
        if image is None:
            dlg = EditMaterialBox(self._mt_window if getattr(self, "_mt_window", None) is not None else self, None,
                                  "New material")
            if dlg.exec() != QtWidgets.QDialog.Accepted:
                return
            v = dlg.values()
            name, image, tile = v["name"], v["image"], v.get("tile", (1.0, 1.0))
        try:
            key = mats.add(self.project, name, image, tile)
        except ValueError as e:
            return self.error(str(e))
        self._mt_changed(f"Added the material {mats.material(self.project, key).name}", [key])

    def _mt_ask_colour(self, arg: str = ""):
        """(name, rgb) typed in *arg*, or picked in the RAL box; None when nothing was."""
        arg = str(arg or "").strip()
        if arg:
            hit, rgb = ral.colour(arg), mats.rgb_of(arg)
            if hit is None and rgb is None:
                found = ral.search(arg)
                hit = (found[0], ral.COLOURS[found[0]][1]) if len(found) == 1 else None
            if hit is not None:
                return ral.label(hit[0]), hit[1]
            if rgb is not None:
                return mats.default_name(mats.hex_of(rgb)), rgb
            self.error(f"“{arg}” is not a RAL Classic colour or a typed colour. Try 7016, jet black, #A1B2C3 or "
                       "161, 178, 195.")
            return None
        dlg = ColourBox(self)
        return dlg.choice() if dlg.exec() == QtWidgets.QDialog.Accepted else None

    def mt_new_ral(self) -> None:
        got = self._mt_ask_colour()
        if got is not None:
            self.mt_new(got[0], mats.colour_picture(got[1]))

    def mt_colour(self, arg: str = "") -> None:
        """RAL: take a RAL Classic or a typed colour in the Paint tool."""
        got = self._mt_ask_colour(arg)
        if got is None:
            return
        self._paint_projected_active = False
        self._active_user_material_key = None
        self._set_material(got[0], mats.colour_picture(got[1]))
        self.set_mode("paint")
        self._mt_say(f"Painting with {got[0]}: click a wall, a roof or a model. {ral.NOTE.split('.')[0]}.")

    def mt_delete_unused(self) -> None:
        gone = mats.delete_unused(self.project)
        if not gone:
            return self._mt_say("Every material in the list is used")
        self._mt_changed(f"Deleted {_n(len(gone), 'unused material')}: {', '.join(gone[:4])}"
                         f"{' …' if len(gone) > 4 else ''} (Ctrl+Z to undo)")

    # ------------------------------------------------------------------ collections
    def mt_load(self, path=None) -> None:
        if path is None:
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Load a material collection", "", COLLECTIONS)
        if not path:
            return
        try:
            new, there = mats.load_collection(self.project, path)
        except ValueError as e:
            return self.error(f"{Path(path).name}: {e}")
        self._mt_changed(f"Loaded {_n(new, 'material')} from {Path(path).name}"
                         + (f"; {there:,} were there already" if there else ""))

    def mt_save(self, path=None, keys=None) -> None:
        """Save materials as a collection: *keys*, else the picked ones, else all."""
        rows = [m for m in mats.materials_in(self.project) if not m.from_map]
        win = getattr(self, "_mt_window", None)
        picked = set(keys or (win.picked() if win is not None else ()))
        rows = [m for m in rows if m.key in picked] if picked else rows
        if not rows:
            return self.error("There are no materials to save yet.")
        if path is None:
            path = self._save_path("Save a material collection", mats.COLLECTION_EXT, COLLECTIONS)
        if not path:
            return
        path = str(path) if str(path).lower().endswith(mats.COLLECTION_EXT) else f"{path}{mats.COLLECTION_EXT}"
        try:
            n = mats.save_collection(rows, path)
        except OSError as e:
            return self.error(f"The collection could not be saved: {e.strerror or e}")
        self._mt_say(f"Saved {_n(n, 'material')} in {Path(path).name}")
