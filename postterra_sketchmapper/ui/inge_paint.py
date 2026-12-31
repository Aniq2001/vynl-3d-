"""The Paint Bucket as IngeTrazo's works (a part of the main window, in ui/more_tools.PARTS). Our own code: IngeTrazo
is GPL, only what its tool does on screen was looked at.

* **Copy from Map / Face first** (the owner's choice, 12-18): Paint opens with it on, so the first click copies a map
  or a face and the next clicks paint with it; a material chosen in the Materials panel is painted at once instead.
  Picked again with a texture already held, a click on a face with no paint pastes it (the owner, 12-19): there is
  nothing to copy there, and taking its "no texture" lost the copied map and took paint off at the next click.
* **Hover**: the face a click would paint is marked orange under the mouse; over a closed group nothing is marked
  (the click paints the group as a whole).
* **Click** on a face paints that face. On a **closed group** the whole group takes the paint, but a face that already
  has its own material keeps it.
* **Pictures** (ground photos, map pictures) are not painted: a click (or Alt+click) takes the picture as the paint
  instead; right after a roof took a photo, a click on the photo gives that roof the part clicked (ui/mappaint.py).
* **Alt**: a tap switches the eyedropper on or off (the cursor shows it); held with a click it samples once. A sample
  of a face with no paint gives **Default**: painting with Default takes the paint off again.
* **Ctrl**+click: the faces **joined** to the clicked one (across their edges) wearing the same material.
  **Ctrl+Shift**: every face of this object with it. **Shift**: every face in the model with it.
  The material is the same when its name and its tile size are the same.
"""
from __future__ import annotations

import re

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

HOVER_RGB = (242, 115, 41)  # IngeTrazo's selection orange
HOVER_NAME = "ig_paint_hover"
SAMPLED = "Material sampled — click a face to paint it"
KINDS = ("walls", "roof", "floor")


def _eyedropper_cursor() -> QtGui.QCursor:
    """A small eyedropper drawn in code; the hot spot is its tip (bottom left)."""
    pm = QtGui.QPixmap(24, 24)
    pm.fill(Qt.transparent)
    p = QtGui.QPainter(pm)
    p.setRenderHint(QtGui.QPainter.Antialiasing)
    for colour, width in ((QtGui.QColor(255, 255, 255), 5.0), (QtGui.QColor(30, 30, 30), 2.4)):
        p.setPen(QtGui.QPen(colour, width, Qt.SolidLine, Qt.RoundCap))
        p.drawLine(QtCore.QPointF(2.5, 21.5), QtCore.QPointF(15.0, 9.0))
    p.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255), 1.4))
    p.setBrush(QtGui.QColor(30, 30, 30))
    p.drawEllipse(QtCore.QPointF(17.5, 6.5), 4.2, 4.2)
    p.end()
    return QtGui.QCursor(pm, 2, 21)


class _AltTap(QtCore.QObject):
    """Sees Alt go down and up with nothing between it: a tap. In Paint a tap toggles the eyedropper (and the menu bar
    does not take it)."""

    def __init__(self, win):
        super().__init__(win)
        self.win = win
        self.down = False
        self.other = False

    def eventFilter(self, obj, e):
        t = e.type()
        if t not in (QtCore.QEvent.KeyPress, QtCore.QEvent.KeyRelease, QtCore.QEvent.MouseButtonPress):
            return False
        w = self.win
        if isinstance(obj, QtWidgets.QWidget) and obj.window() is not w:
            return False
        if t == QtCore.QEvent.MouseButtonPress:
            if self.down:
                self.other = True  # Alt+click samples once: not a tap
            return False
        if e.key() != Qt.Key_Alt:
            if t == QtCore.QEvent.KeyPress and self.down:
                self.other = True  # Alt+key is a shortcut
            return False
        if e.isAutoRepeat():
            return False
        if t == QtCore.QEvent.KeyPress:
            if not self.down:
                self.down, self.other = True, False
                w._ig_paint_cursor()
            return False
        tap = self.down and not self.other
        self.down = False
        if tap and getattr(w, "click_mode", None) == "paint":
            w.toggle_eyedropper()
            return True
        w._ig_paint_cursor()
        return False


class IngePaint:
    _ig_default = False  # the current paint is Default (no material): painting takes paint off
    _ig_hover_key = None
    _ig_auto_pick = False  # Copy from Map / Face came on by itself with the tool (not by Alt or its button)
    _ig_held = False  # a material was copied or chosen since the app opened: there is something to paste

    def _install_inge_paint(self) -> tuple:
        self._ig_alt_tap = _AltTap(self)
        app = QtWidgets.QApplication.instance()
        if app is not None:
            app.installEventFilter(self._ig_alt_tap)
        if hasattr(self, "t_source"):
            self.t_source.currentTextChanged.connect(lambda _t: self._ig_material_chosen())
        act = getattr(self, "tool_actions", {}).get("paint")
        if act is not None:  # the tool picked (its button, the Large Tool Set, the B key): after _tool_chosen
            act.triggered.connect(lambda _=False: self._ig_copy_first())
        return [], {}

    # ------------------------------------------------------------------ Copy from Map / Face first
    def _ig_material_chosen(self):
        """A material was chosen: it is what the next click paints (Default and Copy from Map / Face end)."""
        self._ig_default = False
        self._ig_held = True
        if getattr(self, "_sample_pick_mode", False) and getattr(self, "click_mode", None) == "paint":
            self.set_sample_pick_mode(False, quiet=True)

    def _ig_copy_first(self):
        """The Paint tool picked opens with Copy from Map / Face on: the first click copies a map or a face, the
        next ones paint with it. (A material chosen in the Materials panel opens Paint without it: that is painted.)"""
        if getattr(self, "click_mode", None) != "paint" or getattr(self, "_sample_pick_mode", False):
            return
        self._sample_pick_mode = True
        self._ig_auto_pick = True
        self._ig_paint_cursor()
        if hasattr(self, "_sync_copied_texture_ui"):
            self._sync_copied_texture_ui()
        if self._ig_held and not self._ig_default:
            self.statusBar().showMessage("Click a plain roof or wall to paste the texture you hold, or a map or a "
                                         "painted face to copy that one · tap Alt to paint every face with it")
            return
        self.statusBar().showMessage("Copy from Map / Face: click a map or a face to copy its texture, then click "
                                     "faces to paint with it · tap Alt to paint with the current material")

    def _ig_pastes_instead(self, x, y) -> bool:
        """Copy from Map / Face came on by itself, a texture is held, and the face under the mouse has no paint to
        copy: the click pastes there (Copy from Map / Face goes off)."""
        if not self._ig_auto_pick or not self._ig_held or self._ig_default or self._alt_held():
            return False
        hit = self._model_hit(x, y)
        if hit is None or hit.get("mid") is not None or hit.get("bid") is None:
            return False
        roof = bool(hit.get("roof", False))
        if self.project.face_texture_at(int(hit["bid"]), hit["pos"], hit["normal"], roof_part=roof,
                                        face_key=hit.get("face_key")) is not None:
            return False
        if self._sticker_at(x, y) is not None:
            return False  # a photo stuck there: that is what is copied
        self.set_sample_pick_mode(False, quiet=True)
        return True

    def choose_material(self, name):
        self._ig_material_chosen()  # also when it is the one already chosen: No texture ends
        return super().choose_material(name)

    def use_colour_material(self, rgb):
        self._ig_material_chosen()
        return super().use_colour_material(rgb)

    # ------------------------------------------------------------------ the eyedropper
    def toggle_eyedropper(self) -> bool:
        """A tap of Alt in Paint: the eyedropper on (until one sample is taken) or off again."""
        on = not bool(getattr(self, "_sample_pick_mode", False))
        self.set_sample_pick_mode(on, quiet=True)
        self.statusBar().showMessage("Eyedropper: click a face to take its material · tap Alt to go back" if on
                                     else "Paint Bucket: click a face to paint it · tap Alt for the eyedropper")
        return on

    def set_sample_pick_mode(self, on: bool, *, quiet: bool = False) -> bool:
        self._ig_auto_pick = False  # asked for, or ended
        r = super().set_sample_pick_mode(on, quiet=quiet)
        self._ig_paint_cursor()
        return r

    def _ig_paint_cursor(self):
        """The eyedropper cursor while Alt is down or the eyedropper is on in Paint; the usual one otherwise."""
        it = getattr(getattr(self, "plotter", None), "interactor", None)
        if it is None:
            return
        tap = getattr(self, "_ig_alt_tap", None)
        want = getattr(self, "click_mode", None) == "paint" and (
            bool(getattr(self, "_sample_pick_mode", False)) or bool(tap is not None and tap.down))
        if want and not getattr(self, "_ig_cursor_on", False):
            if not hasattr(IngePaint, "_ig_cursor"):
                IngePaint._ig_cursor = _eyedropper_cursor()
            it.setCursor(IngePaint._ig_cursor)
            self._ig_cursor_on = True
        elif not want and getattr(self, "_ig_cursor_on", False):
            it.unsetCursor()
            self._ig_cursor_on = False

    def sample_material(self, hit) -> bool:
        self._ig_default = False
        prj = self.project
        if hit is not None and hit.get("mid") is None and hit.get("bid") is not None:
            bid = int(hit["bid"])
            fk = hit.get("face_key") or prj.face_key_at(bid, hit["pos"], hit["normal"],
                                                        roof_part=bool(hit.get("roof", False)))
            photo = self._sample_photo(hit) if hasattr(self, "_sample_photo") else None
            if photo is None and prj.face_texture_at(bid, hit["pos"], hit["normal"],
                                                     roof_part=bool(hit.get("roof", False)), face_key=fk) is None:
                self._ig_default = True  # an unpainted face: the paint is Default
                self._ptx_sync_none()  # the Textures box marks that
                self.statusBar().showMessage("Default material sampled — click a face to take its paint off")
                return True
        ok = super().sample_material(hit)
        if ok and self.statusBar().currentMessage().startswith("Took "):
            self.statusBar().showMessage(SAMPLED)
        return ok

    def _set_material(self, *a, **k):
        self._ig_material_chosen()
        return super()._set_material(*a, **k)

    def _set_colour_material(self, rgb):
        self._ig_material_chosen()
        return super()._set_colour_material(rgb)

    # ------------------------------------------------------------------ hover
    def _paint_hover(self, x, y):
        """Mark the face a click would paint (nothing over a closed group or a picture)."""
        if getattr(self, "synchronous", False):
            self._ig_hover_now(x, y)
            return
        self._ig_hover_at = (x, y)
        t = getattr(self, "_ig_hover_timer", None)
        if t is None:
            t = self._ig_hover_timer = QtCore.QTimer(self)
            t.setSingleShot(True)
            t.timeout.connect(lambda: self._ig_hover_now(*self._ig_hover_at))
        if not t.isActive():
            t.start(16)

    def _ig_hover_now(self, x, y):
        if getattr(self, "click_mode", None) != "paint":
            self._ig_hover_clear()
            return
        try:
            f = self._face_under(x, y)
        except Exception:  # noqa: BLE001 - a hover must never break the mouse
            f = None
        if f is None:
            self._ig_hover_clear()
            return
        key = (f["bid"], int(f["face"]), id(f["solid"]))
        if key == self._ig_hover_key:
            return
        from ..gui import poly_mesh

        s = f["solid"]
        V, F, own = s.triangles()
        F = np.asarray(F)[np.asarray(own) == int(f["face"])]
        if not len(F):
            self._ig_hover_clear()
            return
        pl = self.plotter
        a = pl.add_mesh(poly_mesh(np.asarray(V, float), F), name=HOVER_NAME, color=HOVER_RGB, opacity=0.35,
                        pickable=False, reset_camera=False, render=False, lighting=False)
        a.mapper.SetResolveCoincidentTopologyToPolygonOffset()
        a.mapper.SetRelativeCoincidentTopologyPolygonOffsetParameters(-2.0, -4.0)
        self._ig_hover_key = key
        pl.render()

    def _ig_hover_clear(self):
        pl = getattr(self, "plotter", None)
        if self._ig_hover_key is not None or (pl is not None and HOVER_NAME in pl.actors):
            self._ig_hover_key = None
            if pl is not None and HOVER_NAME in pl.actors:
                pl.remove_actor(HOVER_NAME, render=False)
                pl.render()

    def _su_tools_mode_changed(self, mode):
        super()._su_tools_mode_changed(mode)
        if mode != "paint":
            self._ig_hover_clear()
            if getattr(self, "_sample_pick_mode", False):
                self._sample_pick_mode = False
        self._ig_paint_cursor()

    # ------------------------------------------------------------------ what is painted
    def _paint_part_click(self, hit) -> bool:
        m = self.project.model(hit["mid"]) if hit.get("mid") is not None else None
        if m is not None and self._ig_default and not self._ig_is_picture(m):
            return self._ig_default_on_model(hit, m)
        if m is not None and self._ig_is_picture(m):
            if self.sample_material(hit):  # a click on it takes it, as Alt+click does: a click is never nothing
                return True
            self.statusBar().showMessage("A picture is not painted · Alt+click it to take the picture as the paint")
            return True
        return super()._paint_part_click(hit)

    def _ig_default_on_model(self, hit, m) -> bool:
        """Default (No texture in the Textures box) on a 3D model: the part clicked takes back the texture it had
        before it was painted (its own from the file, design_materials.unpainted). Ctrl (or Ctrl+Shift): every part
        of the model; Shift: that part on every copy of it. A model in a closed group of several things: the group's
        own paint (False)."""
        from .. import design_materials as dm
        from .. import map_texture_copy as mtc

        prj = self.project
        part = hit.get("part")
        if prj.groups:
            hb, hm = self._hit_items(hit.get("bid"), m.id)
            if hb or set(hm) - {m.id}:
                return False
        ctrl, shift = self._ig_keys()
        plain = mtc.plain_colour(prj, "walls")
        if m.id in prj.locked_items()[1]:
            self._hint(f"Model #{m.id} is on a locked layer: unlock it to bring its texture back")
            return True
        if ctrl or part is None or not 0 <= int(part) < len(m.parts):
            if not any(getattr(p, "orig", None) is not None for p in m.parts):
                self.statusBar().showMessage(f"{m.name} already has its own textures: it was not painted")
                return True
            prj.checkpoint()
            m.parts = [dm.unpainted(p, plain) for p in m.parts]
            m._bounds_cache = None
            msg = f"{m.name} has its own textures back (Ctrl+Z to undo)"
        else:
            if getattr(m.parts[int(part)], "orig", None) is None:
                self.statusBar().showMessage("That part already has its own texture: it was not painted · "
                                             "Ctrl+click: the whole model")
                return True
            try:
                n = dm.paint_part(prj, m.id, int(part), colour=plain, every_copy=shift, restore=True)
            except ValueError as e:
                self._hint(str(e))
                return True
            where = f" on all {n} copies" if shift and n > 1 else ""
            msg = (f"That part of {m.name} has its own texture back{where} · Ctrl+click: the whole model "
                   "(Ctrl+Z to undo)")
        self.render_model()
        if hasattr(self, "_after_model_change"):
            self._after_model_change()
        self.statusBar().showMessage(msg)
        return True

    def _ig_keys(self) -> tuple:
        """(Ctrl, Shift) held with the click."""
        try:
            iren = self.plotter.iren.interactor
            return bool(iren.GetControlKey()), bool(iren.GetShiftKey())
        except Exception:  # noqa: BLE001 - no view: a plain click
            return False, False

    @staticmethod
    def _ig_is_picture(m) -> bool:
        from . import photo_grips
        from .. import map_texture_copy as mtc

        try:
            return bool(photo_grips.is_photo_ground(m) or mtc.is_ground_map_model(m))
        except Exception:  # noqa: BLE001
            return False

    @staticmethod
    def _ig_tex_key(tex, kind):
        if tex is None:
            return ("plain", kind)
        if getattr(tex, "pinned", None) is not None:  # a map piece is fitted to each face: its name alone says which
            return ("piece", tex.name or id(tex.image))
        size = (round(float(tex.tile_w), 3), round(float(tex.tile_h), 3))
        return ("named", tex.name, size) if tex.name else ("picture", id(tex.image), size)

    def _surface_key(self, bid, kind):
        """The material's name (or picture) and its tile size: bricks twice as big are another material."""
        prj = self.project
        base = super()._surface_key(bid, kind)
        tex = prj.building_textures.get(bid, {}).get(kind) or prj.textures.get(kind)
        return base if tex is None else self._ig_tex_key(tex, kind)

    def _face_mat_key(self, bid, face_key, kind):
        base = super()._face_mat_key(bid, face_key, kind)
        tex = self.project.face_texture_at(bid, face_key=face_key)
        return base if tex is None else self._ig_tex_key(tex, kind)

    def _ig_closed_target(self, hit) -> bool:
        """True when a click on *hit* paints a closed group as a whole (as the Paint Bucket's click does)."""
        if not self.project.groups:
            return False
        hb, hm = self._hit_items(hit.get("bid"), hit.get("mid"))
        kind, iid = ("model", hit["mid"]) if hit.get("mid") is not None else ("building", hit.get("bid"))
        return len(hb) + len(hm) > 1 or self._group_target(kind, iid) is not None

    def _ig_paint(self):
        """(name, SurfaceTexture or None for Default), or None when no material is chosen."""
        if self._ig_default:
            return "Default", None
        mat = self._current_material()
        if mat is None:
            return None
        from ..project import SurfaceTexture

        name, img = mat
        return name, SurfaceTexture(img, float(self.t_w.value()), float(self.t_h.value()), name)

    def _paint_with_keys(self, hit, clicked_sticker=None) -> bool:
        if hit is None or hit.get("bid") is None or hit.get("mid") is not None:
            return False
        iren = self.plotter.iren.interactor
        ctrl, shift = bool(iren.GetControlKey()), bool(iren.GetShiftKey())
        if not (ctrl or shift):
            if not self._ig_default or self._ig_closed_target(hit):  # the usual one-face paint, or the whole group
                return super()._paint_with_keys(hit, clicked_sticker)
            mode = "face"
        else:
            mode = "connected" if ctrl and not shift else ("object" if ctrl else "model")
        paint = self._ig_paint()
        if paint is None:
            self.error("Choose a material first (Materials panel).")
            return False
        prj = self.project
        bid = int(hit["bid"])
        fk0 = hit.get("face_key") or prj.face_key_at(bid, hit["pos"], hit["normal"],
                                                     roof_part=bool(hit.get("roof", False)))
        if not fk0:
            return False
        key = self._face_mat_key(bid, fk0, prj._face_key_kind(bid, fk0))
        faces = self._ig_matching_faces(bid, fk0, key, mode)
        n = self._ig_apply(faces, paint[1], clicked_sticker)
        if mode == "face":
            self.statusBar().showMessage("Paint taken off the face (Ctrl+Z to undo)")
        else:
            self.statusBar().showMessage(f"Material replaced on {n} face{'s' if n != 1 else ''}")
        return True

    def _ig_matching_faces(self, bid, fk0, key, mode) -> dict:
        """{building id: [face keys]} that a click with *mode* changes."""
        prj = self.project
        if mode == "face":
            return {bid: list(prj.merged_face_keys(bid, fk0))}
        if mode == "connected":
            return self._ig_flood(bid, fk0, key)
        scope = [bid] if mode == "object" else [b.id for b in prj.buildings]
        if getattr(self, "edit_path", None):
            in_ctx, _ = prj.group_items(self.edit_context)
            scope = [i for i in scope if i in in_ctx or i == bid]
        locked = set()
        for g in prj.groups:
            if getattr(g, "locked", False):
                locked.update(prj.group_items(g.id)[0])
        out = {}
        for i in scope:
            if i in locked and i != bid:
                continue
            fks = [fk for fk, k in prj.building_face_keys(i) if self._face_mat_key(i, fk, k) == key]
            if fks:
                out[i] = fks
        out.setdefault(bid, [])
        if fk0 not in out[bid]:
            out[bid].append(fk0)
        return out

    def _ig_face_points(self, b) -> dict:
        """{face key: (n, 3) corner points} for building *b* (the same faces as Project.building_face_keys)."""
        from shapely.geometry.polygon import orient

        out = {}
        if b.solid is not None:
            s = b.solid
            for fi, face in enumerate(s.faces):
                out[f"solid:{fi}"] = np.asarray(s.vertices[face[0]], float)
        else:
            poly = orient(b.polygon, 1.0)
            z0, z1 = float(b.base_z), float(b.roof_z)
            for ri, ring in enumerate([poly.exterior, *poly.interiors]):
                c = np.asarray(ring.coords)[:, :2]
                for e in range(len(c) - 1):
                    a, d = c[e], c[e + 1]
                    out[f"wall:{ri}:{e}"] = np.array([[a[0], a[1], z0], [d[0], d[1], z0], [d[0], d[1], z1],
                                                      [a[0], a[1], z1]], float)
            ext = np.asarray(poly.exterior.coords)[:-1, :2]
            out["roof:0"] = np.column_stack([ext, np.full(len(ext), z1)])
            out["floor:0"] = np.column_stack([ext, np.full(len(ext), z0)])
        roof = getattr(b, "roof", None)
        if roof is not None:
            rs = roof.solid
            for fi, face in enumerate(rs.faces):
                out[f"roof_solid:{fi}"] = np.asarray(rs.vertices[face[0]], float)
        return out

    def _ig_flood(self, bid, fk0, key) -> dict:
        """Faces joined to (*bid*, *fk0*) across shared edges (two shared corners), all wearing *key*."""
        prj = self.project
        cands = sorted(self._connected_buildings(bid)) if hasattr(self, "_connected_buildings") else [bid]
        corners, kinds = {}, {}
        for i in cands:
            b = prj.building(i)
            if b is None:
                continue
            kind_of = dict(prj.building_face_keys(i))
            for fk, pts in self._ig_face_points(b).items():
                if fk in kind_of:
                    corners[(i, fk)] = {tuple(v) for v in np.round(pts / 0.01).astype(np.int64)}
                    kinds[(i, fk)] = kind_of[fk]
        start = (bid, fk0)
        seen, todo = {start}, [start]
        same = {f for f in corners if f != start and self._face_mat_key(f[0], f[1], kinds[f]) == key}
        while todo:
            c0 = corners.get(todo.pop(), set())
            for f in list(same):
                if len(c0 & corners[f]) >= 2:
                    same.discard(f)
                    seen.add(f)
                    todo.append(f)
        out = {}
        for i, fk in seen:
            out.setdefault(i, []).append(fk)
        return out

    def _ig_apply(self, faces: dict, tex, clicked_sticker=None) -> int:
        """Paint (or, *tex* None, take the paint off) the faces {bid: [face keys]}; one undo step. A kind whose every
        face is chosen takes it as the building's own material. Returns how many faces changed."""
        prj = self.project
        extra = (clicked_sticker,) if clicked_sticker is not None else ()
        before_st = len(prj.stickers)
        prj.checkpoint()
        n = 0
        for bid, fks in faces.items():
            bid = int(bid)
            keys = set()
            for fk in fks:
                keys.update(prj.merged_face_keys(bid, fk))
            by_kind = {}
            for fk, k in prj.building_face_keys(bid):
                by_kind.setdefault(k, []).append(fk)
            slot = prj.building_face_textures.setdefault(bid, {})
            for k, all_k in by_kind.items():
                chosen = [fk for fk in all_k if fk in keys]
                if not chosen:
                    continue
                n += len(chosen)
                own = prj.building_textures.setdefault(bid, {})
                if len(chosen) == len(all_k):  # the whole surface
                    prj.clear_geotiff_follow(bid, {k})  # the map it showed does not come back over the paint
                    for fk in all_k:
                        slot.pop(fk, None)
                    if tex is None:
                        own.pop(k, None)
                    else:
                        own[k] = tex
                    prj._clear_stickers_on_surfaces(bid, {k}, extra=extra)
                    continue
                if tex is None and own.get(k) is not None:  # keep the rest of the surface as it looks now
                    prj.clear_geotiff_follow(bid, {k})
                    for fk in all_k:
                        slot.setdefault(fk, own[k])
                    own.pop(k, None)
                for fk in chosen:
                    if tex is None:
                        slot.pop(fk, None)
                    else:
                        slot[fk] = tex
                prj._clear_stickers_on_faces(bid, chosen, extra=extra)
            if not slot:
                prj.building_face_textures.pop(bid, None)
            if not prj.building_textures.get(bid, True):
                prj.building_textures.pop(bid, None)
        self._ig_after_paint(before_st)
        return n

    def _ig_after_paint(self, before_st):
        prj = self.project
        if getattr(self, "edit_path", None) and hasattr(self, "_components_after_change"):
            self._components_after_change()
        self.render_model()
        if before_st - len(prj.stickers) > 0:
            self.render_stickers()
            self._refresh_placed_list()
            self._stickers_changed()
            if hasattr(self, "render_handles"):
                self.render_handles(render=False)

    def _paint_group(self, bids, mids, hit) -> bool:
        """A closed group as a whole: its faces with no material of their own take the paint; the others keep it."""
        if not bids and not mids:
            return super()._paint_group(bids, mids, hit)
        paint = self._ig_paint()
        if paint is None:
            self.error("Choose a material first (Materials panel).")
            return False
        name, tex = paint
        prj = self.project
        kind, iid = ("model", hit["mid"]) if hit.get("mid") is not None else ("building", hit.get("bid"))
        gid = prj.pick_target(kind, iid, getattr(self, "edit_context", None)) if prj.groups else None
        g = next((g for g in prj.groups if g.id == gid), None)
        gname = (getattr(g, "name", "") or getattr(g, "definition", "") or "Group") if g is not None else "Group"
        plain = 0
        for b in bids:
            own = set(prj.building_face_textures.get(int(b), {}))
            plain += sum(1 for fk, _k in prj.building_face_keys(int(b)) if fk not in own)
        plain_models = [m for m in mids if prj.model(m) is not None and not self._ig_is_picture(prj.model(m))
                        and all(p.image is None and p.color is None for p in prj.model(m).parts)
                        and prj.model(m).color is None]
        locked_m = prj.locked_items()[1]
        textured_models = [m for m in mids if tex is None and m not in locked_m and prj.model(m) is not None
                           and not self._ig_is_picture(prj.model(m))
                           and any(getattr(p, "orig", None) is not None for p in prj.model(m).parts)]  # No texture
        if not plain and not plain_models and not textured_models:
            self.statusBar().showMessage(f"{gname}: every face has its own material, so nothing changed — open it "
                                         "and paint the faces", 10000)
            return True
        before_st = len(prj.stickers)
        prj.checkpoint()
        for b in bids:
            prj.clear_geotiff_follow(int(b), KINDS)  # the map it showed does not come back over the paint
            own = prj.building_textures.setdefault(int(b), {})
            for k in KINDS:
                if tex is None:
                    own.pop(k, None)
                else:
                    own[k] = tex
            if not own:
                prj.building_textures.pop(int(b), None)
        if plain_models and tex is not None:
            from ..design_materials import paint_models

            paint_models(prj, sorted(plain_models), tex.image, (tex.tile_w, tex.tile_h), checkpoint=False)
        if textured_models:
            from .. import design_materials as dm
            from .. import map_texture_copy as mtc

            plain_rgb = mtc.plain_colour(prj, "walls")
            for mid in textured_models:
                mm = prj.model(mid)
                mm.parts = [dm.unpainted(p, plain_rgb) for p in mm.parts]  # their own textures back
                mm._bounds_cache = None
        self._ig_after_paint(before_st)
        self._after_model_change()
        self.statusBar().showMessage(f"{gname} painted as a whole; a face that already had its own material keeps it")
        return True

