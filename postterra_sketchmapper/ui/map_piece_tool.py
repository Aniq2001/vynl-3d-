"""Copy Map Piece (a part of the main window): take a piece of the map as a picture, paste it on any face.

* The tool (More › Copy Map Piece, the MAPPIECE command): click two corners on the map (a GeoTIFF / TIFF, an aerial
  ground photo, the map plate): that rectangle of the map is copied. One click and a click on the same spot copies
  the patch of one colour there instead (a roof seen from above).
* The Paint Bucket: Alt+click (or the Eyedropper) on the map copies the patch of one colour under the click.
* Then the Paint Bucket holds the piece: each face clicked takes it, fitted to that face, glued to its building
  (map_piece.py). Moving, turning or copying the building keeps the same picture; Save and Open keep it too.
  A 3D model clicked takes it stretched over the part, as any whole photo.
* Paste Texture (Ctrl+Shift+V) puts what was copied on the kind of face the mouse points at: a wall (all walls of the
  chosen buildings, when it is one of theirs), else the roofs.
* As IngeTrazo's Paint (ui/inge_paint.py): copying a face that has a piece takes that piece; Ctrl+click pastes it on
  the joined faces wearing the same material, Ctrl+Shift on every such face of the object, Shift on every such face
  in the model; a closed group takes it on each face with no material of its own. Each is one undo step.
"""
from __future__ import annotations

import contextlib

import numpy as np
import pyvista as pv

from .. import map_piece as mp
from .. import map_texture_copy as mtc
from .section_box_part import add_tool

MODE = "mappiece"
LABEL = "Copy Map Piece"
ICON = "map-piece"
HINT = ("Copy Map Piece: click two corners on the map, or click twice on one spot to take the roof (the patch of one "
        "colour) there · then click faces to paste it · Esc cancels")
STEPS = ("Copy a piece of the map and paste it on faces: it stays on them when the building moves.",
         ["Click one corner of the piece on the map (a GeoTIFF, a TIFF or the map plate).",
          "Click the opposite corner: that piece is copied, and the Paint Bucket holds it.",
          "Click any wall or roof: the piece is laid over that face. Move the building: the picture stays."],
         ["Click twice on the same spot: the patch of one colour there is copied (a roof seen from above)",
          "With the Paint Bucket, Alt+click on the map does the same",
          "Ctrl+Z takes back a paste"])
PREVIEW = "#f97316"
SAME_SPOT = 0.6  # metres: a second click this close to the first takes the patch of one colour there
LIFT = 0.05  # the rectangle is drawn this far above the map, so it shows


class MapPiecePart:
    _mpc_start = None  # (first corner (x, y, z), the map model clicked)
    _map_piece = None  # the MapPiece the Paint Bucket holds

    def _install_map_piece(self) -> tuple:
        act = add_tool(self, MODE, LABEL, HINT, STEPS, ICON)
        tools = self._menu_named("Tools")
        acts = tools.actions()
        copy_act = getattr(self, "copy_texture_act", None)
        at = acts.index(copy_act) + 1 if copy_act in acts else len(acts)
        tools.insertAction(acts[at] if at < len(acts) else None, act)

        def run(text=""):
            self._tool_chosen(MODE)
            return self.click_mode == MODE

        return [(MODE, "mapcopy", "Copy a piece of the map (two corners) and paste it on faces: it stays "
                                           "on them when the building moves.", LABEL)], {MODE: run}

    # ------------------------------------------------------------------ the piece
    def take_map_piece(self, piece) -> bool:
        """Make *piece* (a map_piece.MapPiece) the Paint Bucket's material: faces clicked next take it."""
        if piece is None:
            self._hint("There is no map there to copy: point at the map (a GeoTIFF, a TIFF or the map plate)")
            return False
        self._map_piece = piece
        self._paint_projected_active = False
        self._copied_texture = mtc.MapTextureSample(kind="material", label=piece.name, image=piece.image,
                                                    tile=piece.size, fit=True)
        self._set_material(piece.name, piece.image, tile=piece.size, fit=True)
        if getattr(self, "click_mode", None) != "paint" and hasattr(self, "set_mode"):
            self.set_mode("paint")
        if hasattr(self, "_sync_copied_texture_ui"):
            self._sync_copied_texture_ui()
        w, h = piece.size
        if piece.place is not None:
            msg = (f"Copied the map {piece.source} · click a roof or a wall: it takes the photo of its own place, and "
                   "keeps it when the building moves")
        else:
            msg = (f"Copied a {w:.1f} × {h:.1f} m piece of {piece.source or 'the map'} · click any wall or roof to "
                   "paste it · it stays on the face when the building moves")
        self.statusBar().showMessage(msg)
        if hasattr(self, "cmd_bar"):
            self.cmd_bar.log(msg)
        note = getattr(self, "mat_note", None)
        if note is not None:
            note.setText(f"Painting with {piece.name}: click a wall or roof · it stays there when the building moves.")
        return True

    def map_piece_active(self) -> bool:
        """Is the Paint Bucket holding a copied map piece now (not another material chosen since)?"""
        piece = self._map_piece
        custom = getattr(self, "_custom_texture", None)
        src = getattr(self, "t_source", None)
        return (piece is not None and custom is not None and custom[0] == piece.name and src is not None
                and src.currentIndex() == src.count() - 1)

    def copy_map_piece_at(self, pos, model=None) -> bool:
        """Copy the patch of one colour round *pos* (x, y[, z]) on the map."""
        p = np.asarray(pos, float)
        return self.take_map_piece(mp.copy_piece_at(self.project, float(p[0]), float(p[1]), model))

    def copy_map_whole(self, model=None) -> bool:
        """Copy the map itself: each roof pasted on takes the photo of its own place (map_piece.copy_whole)."""
        return self.take_map_piece(mp.copy_whole(self.project, model))

    def copy_map_piece(self, a, b, model=None) -> bool:
        """Copy the rectangle of the map with opposite corners *a* and *b* ((x, y[, z]))."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        piece = mp.copy_piece(model, (a[0], a[1], b[0], b[1]), project=self.project)
        return self.take_map_piece(piece)

    # ------------------------------------------------------------------ the Paint Bucket pastes it
    def _paint_map_piece(self, x, y) -> bool:
        """A Paint Bucket click while it holds a map piece: the face clicked takes it (True when handled)."""
        if getattr(self, "_ig_default", False):  # No texture (the Textures box): the paint comes off (ui/inge_paint.py)
            hit = self._model_hit(x, y)
            m = self.project.model(hit["mid"]) if hit is not None and hit.get("mid") is not None else None
            if m is not None and hasattr(self, "_ig_is_picture") and self._ig_is_picture(m):
                self._hint("No texture leaves a map or a photo as it is: click a building or a 3D model")
                return True
            return False
        if not self.map_piece_active():
            return False
        hit = self._model_hit(x, y)
        if hit is None:
            ground = self._ground_map_hit_at(x, y) if hasattr(self, "_ground_map_hit_at") else None
            self._hint("This is the map: click a wall or roof to paste the piece (Alt+click copies another piece)"
                       if ground is not None else "Click a wall or roof of a building to paste the piece")
            return True
        if hit.get("mid") is not None:
            m = self.project.model(hit["mid"])
            if m is not None and mtc.is_ground_map_model(m):
                self._hint("This is the map: click a wall or roof to paste the piece (Alt+click copies another piece)")
                return True
            if self._map_piece.place is not None and m is not None:
                return self._mpc_place_on_models(hit, m)  # the map itself: the photo of the model's own place
            return False  # a 3D model: painted with the whole picture, as any photo (the Paint Bucket's own way)
        ctrl, shift = self._mpc_keys()
        if ctrl or shift:  # IngeTrazo's Ctrl (joined), Ctrl+Shift (this object), Shift (the whole model)
            return self._mpc_paste_matching(hit, "connected" if ctrl and not shift else ("object" if ctrl else "model"))
        if hasattr(self, "_ig_closed_target") and self._ig_closed_target(hit):  # a closed group as a whole
            prj = self.project
            hb, hm = self._hit_items(hit.get("bid"), None)
            if self._map_piece.place is not None and hm:
                return self._mpc_place_on_group(hb, hm)
            faces = {int(b): [fk for fk, _k in prj.building_face_keys(int(b))
                              if fk not in prj.building_face_textures.get(int(b), {})] for b in hb}
            n = self.paste_map_piece_on({b: f for b, f in faces.items() if f})
            if not n:
                self.statusBar().showMessage("Every face of the group has its own material, so nothing changed — open "
                                             "it and paste on the faces", 10000)
            return True
        return self.paste_map_piece(hit)

    def _mpc_place_on_models(self, hit, m) -> bool:
        """A click on 3D model *m* with the whole map held: the part clicked takes the photo of its own place, seen
        from above, as a roof does (Shift+click: the whole model). In a closed group: the group as a whole."""
        hb, hm = self._hit_items(None, m.id) if self.project.groups else ([], [m.id])
        if hb or set(hm) - {m.id}:
            return self._mpc_place_on_group(hb, hm, clicked=m.id)
        part = hit.get("part")
        whole = part is None or len(m.parts) <= 1 or self._mpc_keys()[1]
        self._apply_projected_to_targets(self._map_piece.place, [], [m.id], part_index=None if whole else int(part),
                                         all_parts=whole)
        return True

    def _mpc_plain_models(self, mids, clicked=None) -> list:
        """The 3D models of *mids* a group's paint may go on: those with no colour or picture of their own, and the
        one clicked; never a map or a locked one."""
        prj = self.project
        locked = prj.locked_items()[1]
        out = []
        for i in sorted(int(i) for i in mids):
            m = prj.model(i)
            if m is None or i in locked or mtc.is_ground_map_model(m):
                continue
            if i == clicked or (m.color is None and all(p.image is None and p.color is None for p in m.parts)):
                out.append(i)
        return out

    def _mpc_place_on_group(self, bids, mids, clicked=None) -> bool:
        """The whole map on a closed group, one undo step: each face and model of it with no paint of its own takes
        the photo of its own place."""
        prj = self.project
        faces = {int(b): [fk for fk, _k in prj.building_face_keys(int(b))
                          if fk not in prj.building_face_textures.get(int(b), {})] for b in bids}
        n, k = self._mpc_place_on({b: f for b, f in faces.items() if f}, self._mpc_plain_models(mids, clicked))
        if not n and not k:
            self.statusBar().showMessage("Every face of the group has its own material, so nothing changed — open "
                                         "it and paste on the faces", 10000)
        return True

    def _mpc_place_on(self, faces: dict, mids, piece=None) -> tuple:
        """The held map (else *piece*, a map too) on building *faces* and on the whole of models *mids*, each its own
        place: one undo step. (faces, models) that took it."""
        from ..solid_ops import _OneStep

        prj, piece = self.project, piece or self._map_piece
        n = k = 0
        if not mids and not any(faces.values()):
            return 0, 0
        with _OneStep(prj):
            if any(faces.values()):
                n = self.paste_map_piece_on(faces, piece)
            for i in mids:
                k += bool(mtc.apply_sample_to_model(prj, i, piece.place, all_parts=True, checkpoint=not k))
        if k:
            self._after_model_change()
            on = ([self._walls_said(faces)] if n else []) + [f"{k} 3D model{'s' if k != 1 else ''}"]
            self.statusBar().showMessage(f"Pasted {piece.name} on {' and '.join(on)} (Ctrl+Z to undo)")
        return n, k

    def _mpc_keys(self) -> tuple:
        """(Ctrl, Shift) held with the click."""
        try:
            iren = self.plotter.iren.interactor
            return bool(iren.GetControlKey()), bool(iren.GetShiftKey())
        except Exception:  # noqa: BLE001 - no view: a plain click
            return False, False

    def _mpc_paste_matching(self, hit, mode: str) -> bool:
        prj = self.project
        bid = int(hit["bid"])
        fk0 = hit.get("face_key") or prj.face_key_at(bid, hit["pos"], hit["normal"],
                                                      roof_part=bool(hit.get("roof", False)))
        if not fk0 or not hasattr(self, "_ig_matching_faces"):
            return self.paste_map_piece(hit)
        key = self._face_mat_key(bid, fk0, prj._face_key_kind(bid, fk0))
        self.paste_map_piece_on(self._ig_matching_faces(bid, fk0, key, mode))
        return True

    def paste_map_piece_on(self, faces: dict, piece=None, checkpoint: bool = True) -> int:
        """Lay the held piece (else *piece*) over each of the faces {building id: [face keys]}, each fitted to its face
        and glued to its building: one undo step. Returns how many faces took it."""
        piece = piece or self._map_piece
        prj = self.project
        if piece is None or not any(faces.values()):
            return 0
        before_st = len(prj.stickers)
        n, walls, why = 0, {}, ""
        for bid, fks in faces.items():
            done = set()
            for fk in fks:
                if fk in done:
                    continue
                try:
                    mp.paste_on_face(prj, int(bid), fk, piece, checkpoint=checkpoint and not n, walls=walls)
                except ValueError as e:
                    why = str(e)
                    continue
                keys = prj.merged_face_keys(int(bid), fk)
                done.update(keys)
                n += len(keys)
        if not n:
            self.statusBar().showMessage(f"Nothing was pasted: {why}")
            return 0
        if hasattr(self, "_ig_after_paint"):
            self._ig_after_paint(before_st)
        else:
            self.render_model()
        self.statusBar().showMessage(f"Pasted {piece.name} on {self._walls_said(faces, n)} · it stays there when the "
                                     "buildings move (Ctrl+Z to undo)")
        return n

    def _walls_said(self, faces: dict, n: int = 0) -> str:
        """In words, what the building faces *faces* {building id: [face keys]} are: "1 wall", "the walls of 2
        buildings", else "*n* faces" (a wall can be more than one face: with a gable over it, or round a door)."""
        prj = self.project
        there = {int(b): set(fks) for b, fks in faces.items() if fks}
        n = n or sum(len(fks) for fks in there.values())
        kind = {b: {fk for fk, k in prj.building_face_keys(b) if k == "walls"} for b in there}
        if len(there) == 1 and all(len(fks) == 1 and fks <= kind[b] for b, fks in there.items()):
            return "1 wall"
        if there and all(fks == kind[b] for b, fks in there.items()):
            return f"the walls of {len(there)} building{'s' if len(there) != 1 else ''}"
        return f"{n} face{'s' if n != 1 else ''}"

    def _copied_piece(self):
        """The map or the piece of one that was copied last, whatever the Paint Bucket holds by now; else None."""
        piece, sample = self._map_piece, getattr(self, "_copied_texture", None)
        return piece if piece is not None and sample is not None and sample.label == piece.name else None

    def sample_material(self, hit) -> bool:
        """Copying a face that wears a map piece takes that piece (fitted and glued where it is pasted next)."""
        if hit is not None and hit.get("mid") is None and hit.get("bid") is not None:
            prj = self.project
            bid = int(hit["bid"])
            fk = hit.get("face_key") or prj.face_key_at(bid, hit["pos"], hit["normal"],
                                                        roof_part=bool(hit.get("roof", False)))
            tex = prj.face_texture_at(bid, face_key=fk) if fk else None
            if mp.is_pinned(tex):
                return self.take_map_piece(mp.MapPiece(np.asarray(tex.image), (0.0, 0.0, float(tex.tile_w),
                                                                                float(tex.tile_h)),
                                                       tex.name or mp.NAME, "the face"))
        return super().sample_material(hit)

    def paste_map_piece(self, hit) -> bool:
        """Lay the held piece over the face of building *hit* (a _model_hit result): one undo step."""
        piece = self._map_piece
        if piece is None or hit is None or hit.get("bid") is None:
            return False
        prj = self.project
        bid = int(hit["bid"])
        fk = hit.get("face_key") or prj.face_key_at(bid, hit["pos"], hit["normal"],
                                                     roof_part=bool(hit.get("roof", False)))
        if not fk:
            self._hint("Click one face of the building (a wall or the roof)")
            return True
        try:
            mp.paste_on_face(prj, bid, fk, piece)
        except ValueError as e:
            self._hint(str(e))
            return True
        if getattr(self, "edit_path", None) and hasattr(self, "_components_after_change"):
            self._components_after_change()
        self.render_model()
        kind = prj._face_key_kind(bid, fk)
        face = {"walls": "wall", "roof": "roof", "floor": "floor"}.get(kind, "face")
        self.statusBar().showMessage(f"Pasted {piece.name} on the {face} of building #{bid} · it stays there when "
                                     "the building moves (Ctrl+Z to undo)")
        return True

    def _mouse_over_view(self) -> bool:
        it = getattr(getattr(self, "plotter", None), "interactor", None)
        return bool(it is not None and it.underMouse())

    def _paste_targets(self) -> tuple:
        """(building ids, model ids) Paste Texture goes on: the selection; with nothing selected (a map selected to
        copy it is no target) the building or 3D model under the mouse, when the mouse is on the view."""
        bids, mids = self._selection_with_groups()
        if bids or any(not mtc.is_ground_map_model(self.project.model(m)) for m in mids):
            return bids, mids
        at = getattr(self, "_last_mouse", None)
        if at is None or not self._mouse_over_view() or self._in_plan(*at):
            return bids, mids
        hit = self._model_hit(*at)
        if hit is not None and hit.get("mid") is not None:
            m = self.project.model(hit["mid"])
            if m is not None and not mtc.is_ground_map_model(m):
                return [], [int(m.id)]
        elif hit is not None and hit.get("bid") is not None:
            return [int(hit["bid"])], []
        return bids, mids

    def _walls_pointed_at(self) -> dict:
        """{building id: [wall faces]} Paste Texture goes on when the mouse points at a wall: of one of the chosen
        buildings, all walls of all of them; with nothing chosen, that wall. Else {}."""
        at = getattr(self, "_last_mouse", None)
        if at is None or not self._mouse_over_view() or self._in_plan(*at):
            return {}
        hit = self._model_hit(*at)
        fk = self._wall_hit(hit)
        if fk is None:
            return {}
        prj, bid = self.project, int(hit["bid"])
        bids, mids = self._selection_with_groups()
        if bid in bids:
            return {int(b): [k for k, kind in prj.building_face_keys(int(b)) if kind == "walls"] for b in bids}
        if bids or any(not mtc.is_ground_map_model(prj.model(m)) for m in mids):
            return {}
        return {bid: [fk]}

    def _paste_on_walls(self, faces: dict) -> bool:
        """The copied texture (a map, a piece of one, a material or a colour) on the walls *faces* {building id: [face
        keys]} and on the 3D models chosen with them: one undo step."""
        from ..solid_ops import _OneStep

        prj, sample, piece = self.project, self._copied_texture, self._copied_piece()
        no_b, no_m = prj.locked_items()
        faces = {b: fks for b, fks in faces.items() if fks and b not in no_b}
        mids = [m for m in self._selection_with_groups()[1]
                if m not in no_m and not mtc.is_ground_map_model(prj.model(m))]
        if (faces or mids) and sample is None:  # nothing copied, but the Satellite photo or the Street map is the material
            return self.paint_walls_from_map(faces, self.map_material_chosen(), mids=mids)
        if not faces:
            if mids:
                return self.paste_texture_to_selection([], mids)
            self.statusBar().showMessage("Nothing could be pasted: that building is locked, unlock it first")
            return False
        if piece is not None:
            if piece.place is not None and mids:
                return any(self._mpc_place_on(faces, mids, piece))
            with _OneStep(prj) if mids else contextlib.nullcontext():
                n = self.paste_map_piece_on(faces, piece)
                k = self._cut_piece_on_models(mids)
            if n and k:
                self.statusBar().showMessage(f"Pasted {piece.name} on {self._walls_said(faces, n)} and "
                                             f"{k} 3D model{'s' if k != 1 else ''} (Ctrl+Z to undo)")
            return bool(n or k)
        if sample.is_projected:
            return any(self.paste_place_on(faces, sample, mids))
        look, before_st = mtc.surface_of(sample), len(prj.stickers)
        with _OneStep(prj):
            for b, fks in faces.items():
                for fk in fks:
                    prj.set_face_texture(b, fk, look.image, look.tile_w, look.tile_h, look.name)
            k = sum(mtc.apply_sample_to_model(prj, m, sample, all_parts=True) for m in mids)
        if k:
            self._after_model_change()
        self._ig_after_paint(before_st)
        models = f" and {k} 3D model{'s' if k != 1 else ''}" if k else ""
        self.statusBar().showMessage(f"Pasted {look.name} on {self._walls_said(faces)}{models} (Ctrl+Z to undo)")
        return True

    def _cut_piece_on_models(self, mids) -> int:
        """The copied piece of a map on the whole of 3D models *mids*, as a material: how many took it. No undo step of
        its own."""
        n = sum(mtc.apply_sample_to_model(self.project, m, self._copied_texture, all_parts=True, checkpoint=False)
                for m in mids)
        if n:
            self._after_model_change()
        return n

    def paste_place_on(self, faces: dict, sample, mids=(), checkpoint: bool = True) -> tuple:
        """The map *sample* on building faces {building id: [face keys]}, a wall taking the photo of its building's
        place, and on the 3D models *mids*: one undo step (of the caller's, without *checkpoint*). (faces, models) that
        took it."""
        piece = mp.MapPiece(np.asarray(sample.image), sample.bounds, sample.label, sample.label, sample)
        self._pm_last_roofs = None  # (a click on the photo now moves no roof painted before)
        if mids:
            return self._mpc_place_on(faces, mids, piece)
        return self.paste_map_piece_on(faces, piece, checkpoint), 0

    def paste_texture_to_selection(self, bids=None, mids=None, *, surface: str | None = None) -> bool:
        """Ctrl+Shift+V: the walls take it when the mouse points at one (_walls_pointed_at). Else, with a map piece held,
        every roof face of the selected buildings takes it (one undo step), or as before (ui/mappaint.py). *surface*:
        that kind of face, wherever the mouse is."""
        if bids is None and mids is None:
            has = getattr(self, "_copied_texture", None) is not None or self.map_material_chosen() is not None
            faces = self._walls_pointed_at() if has and surface is None else {}
            if faces:
                return self._paste_on_walls(faces)
            bids, mids = self._paste_targets()
        surface = surface or "roof"
        kinds = mtc._normalize_surfaces(surface)
        piece = self._copied_piece()
        if piece is None:
            return super().paste_texture_to_selection(bids, mids, surface=surface)
        if bids is None:
            bids, _m = self._selection_with_groups()
        prj = self.project
        locked = prj.locked_items()[0]
        held = prj.locked_items()[1]
        on = [int(i) for i in mids or () if int(i) not in held and prj.model(int(i)) is not None
              and not mtc.is_ground_map_model(prj.model(int(i)))]
        if piece.place is not None and mids:  # 3D models take the photo of their own place, as roofs do
            faces = {}
            for b in bids:
                if prj.building(int(b)) is not None and int(b) not in locked:
                    faces[int(b)] = [fk for fk, kind in prj.building_face_keys(int(b)) if kind in kinds]
            if any(faces.values()) or on:
                n, k = self._mpc_place_on(faces, on)
                return bool(n or k)
        todo = [(int(b), fk) for b in bids if prj.building(int(b)) is not None and int(b) not in locked
                for fk, kind in prj.building_face_keys(int(b)) if kind in kinds]
        if not todo:
            return super().paste_texture_to_selection(bids, mids, surface=surface)
        prj.checkpoint()
        done, walls = 0, {}
        for bid, fk in todo:
            try:
                mp.paste_on_face(prj, bid, fk, piece, checkpoint=False, include_merged=False, walls=walls)
                done += 1
            except ValueError:
                continue
        k = self._cut_piece_on_models(on)
        self.render_model()
        where, hint = self._walls_said({b: [fk for i, fk in todo if i == b] for b in dict(todo)}, done), ""
        if kinds == ["roof"]:
            where = f"{done} roof face{'s' if done != 1 else ''}"
            hint = " · for the walls: point at one, then Ctrl+Shift+V"
        where += f" and {k} 3D model{'s' if k != 1 else ''}" if k else ""
        self.statusBar().showMessage(f"Pasted {piece.name} on {where} · it stays there when the buildings move "
                                     f"(Ctrl+Z to undo){hint}")
        return done > 0 or k > 0

    # ------------------------------------------------------------------ the tool's clicks
    def _mpc_point(self, x, y):
        """(point on the map, the map model) under the mouse, else (None, None)."""
        hit = self._ground_map_hit_at(x, y) if hasattr(self, "_ground_map_hit_at") else None
        if hit is None:
            hit = self._model_hit(x, y)
            if hit is None or hit.get("mid") is None or not mtc.is_ground_map_model(self.project.model(hit["mid"])):
                return None, None
        return np.asarray(hit["pos"], float)[:3], self.project.model(hit["mid"])

    def _mpc_draw(self, a=None, b=None):
        self.plotter.remove_actor("map_piece_rect", render=False)
        if a is not None and b is not None:
            z = max(float(a[2]), float(b[2])) + LIFT
            ring = np.array([[a[0], a[1], z], [b[0], a[1], z], [b[0], b[1], z], [a[0], b[1], z], [a[0], a[1], z]])
            self.plotter.add_mesh(pv.lines_from_points(ring), color=PREVIEW, line_width=3.0, name="map_piece_rect",
                                  pickable=False, render=False, reset_camera=False, lighting=False)
        self.plotter.render()

    def _mpc_clear(self):
        self._mpc_start = None
        if getattr(self, "plotter", None) is not None:
            self._mpc_draw()

    def _mpc_click(self, x, y) -> bool:
        p, model = self._mpc_point(x, y)
        if p is None:
            self._hint("Point at the map (a GeoTIFF, a TIFF or the map plate)")
            return True
        if self._mpc_start is None:
            self._mpc_start = (p, model)
            self._hint("Click the opposite corner of the piece · click the same spot again to take the roof there")
            return True
        a, model0 = self._mpc_start
        self._mpc_clear()
        if np.hypot(*(p[:2] - a[:2])) < SAME_SPOT:
            return self.copy_map_piece_at(p, model0)
        return self.copy_map_piece(a, p, model0)

    # ------------------------------------------------------------------ the window's hooks
    def _cad_click(self, x, y, ctrl=False) -> bool:
        if super()._cad_click(x, y, ctrl):
            return True
        return self.click_mode == MODE and self._mpc_click(x, y)

    def _su_draw_move(self, x, y) -> bool:
        if self.click_mode != MODE:
            return super()._su_draw_move(x, y)
        if self._mpc_start is not None:
            p, _m = self._mpc_point(x, y)
            if p is not None:
                a = self._mpc_start[0]
                self._mpc_draw(a, p)
                self.statusBar().showMessage(f"Copy Map Piece: {abs(p[0] - a[0]):.1f} × {abs(p[1] - a[1]):.1f} m · "
                                             "click the opposite corner")
        return True

    def _su_tools_mode_changed(self, mode):
        super()._su_tools_mode_changed(mode)
        if mode != MODE and self._mpc_start is not None:
            self._mpc_clear()

    def escape_pressed(self):
        if self._mpc_start is not None and getattr(self, "click_mode", None) == MODE:
            self._mpc_clear()
            self._hint(MODE)
            return
        super().escape_pressed()

    def _tool_busy(self) -> bool:
        return bool(super()._tool_busy() or self._mpc_start is not None)
