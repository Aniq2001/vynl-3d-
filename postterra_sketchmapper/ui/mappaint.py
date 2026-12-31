"""Paint with the map: the Paint Bucket's map materials, its Sample Paint (Alt+click) and Roofs from the map.

* **Satellite photo** and **Street map** are materials (Materials panel, Surface material list). With one of them
  the Paint Bucket gives the clicked building's roof the piece of the map that lies under it, seen from straight
  above, like a projected texture in SketchUp. A group takes it on every roof.
* **Alt+click** with the Paint Bucket takes the material of what is clicked (SketchUp's Sample Paint): a wall's
  brick, a roof's picture, a model's colour. On the map's ground plate it takes the map photo itself, so the next
  roofs clicked get the photo under them (SketchUp's way: sample the Add Location snapshot, paint the roofs).
  On a real textured surface (a scan, a GLB / GDB / OBJ model with photo textures) it copies the real picture under
  the click, a 2 m piece seen straight on; on a photo on a wall (Facade from photos) a detail photo whole (a real
  door or window: it then fits each part it paints) or a piece of the wall photo (design_materials.py).
* **Roofs from the map** (Tools menu, Materials panel, the MAPROOFS command): every roof (the selected buildings,
  else all) gets the photo in one go, and the map is laid on the ground under the site. One undo step.

The design has to be on the map first (Find location / Location on Earth). The tiles come from the map's own
servers and disk cache, only when the user asks (one of the above); a photo fetched once is kept for the next
roofs, and the ground plate keeps it in the project, so painting more roofs later needs no internet.

A mixin like MapTools: it uses the window's project, error, statusBar, cmd_bar, run_task, _model_hit, _hit_items,
_selected_building_ids, _after_model_change, t_source, t_w, t_h, and the Materials panel when it is built.
"""
from __future__ import annotations

import contextlib

import numpy as np
import shapely
from PySide6 import QtWidgets
from PySide6.QtCore import Qt

from .. import design_materials as dm
from .. import map_piece as mp
from .. import map_texture_copy as mtc
from .. import mapphoto
from ..geo import GeoFrame, LocationError
from ..solid_ops import _OneStep
from . import store
from .mappicker import SOURCES, NetworkFetcher

MAP_MATERIALS = {name: key for key, name in mapphoto.NAMES.items()}  # "Satellite photo": "satellite", ...
NO_BARE_WALL = ("Nothing changed: there is no wall without its own material · to paint one of a group, open the group "
                "(double-click) and click the wall")
NEED_PLACE = ("Put the design on the map first (File → Find location on the map, or File → Export for maps → "
              "Location on Earth): then the roofs can take the map's photo of the place.")


def _flag(value, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return bool(value)


def _rgb_swatch_pixmap(arr: np.ndarray, size: int = 32):
    from PySide6 import QtGui

    rgb = np.ascontiguousarray(np.asarray(arr)[..., :3], dtype=np.uint8)
    h, w = rgb.shape[:2]
    qimg = QtGui.QImage(rgb.data, w, h, 3 * w, QtGui.QImage.Format_RGB888).copy()
    pix = QtGui.QPixmap.fromImage(qimg)
    return pix.scaled(size, size, Qt.KeepAspectRatioByExpanding, Qt.SmoothTransformation)


def _text_input_focused() -> bool:
    w = QtWidgets.QApplication.focusWidget()
    return isinstance(w, (QtWidgets.QLineEdit, QtWidgets.QTextEdit, QtWidgets.QPlainTextEdit,
                          QtWidgets.QAbstractSpinBox))


class MapPaintTools:
    def _init_map_paint(self):
        self._map_photos = {}  # (source, place) -> the MapPhoto fetched last, for more roofs without the web
        self._map_job_n = 0  # the newest fetch; an older one's tiles are dropped when they come
        self._photo_again = None  # (what it is for, a call that asks again) of the fetch under way
        self._photo_waiting = []  # those of clicks whose fetch a newer one dropped: asked again when that one is done
        self._own_map_fetcher = None
        self.map_paint_busy = False
        self._copied_texture: mtc.MapTextureSample | None = None
        self._sample_pick_mode: bool = False
        self._paint_projected_active: bool = False

    def _init_map_texture_actions(self):
        """Wire Ctrl+Shift+C / Ctrl+Shift+V and Edit/Tools menu entries to SketchUp-style Map/Face copy & paste."""
        from PySide6 import QtGui

        copy_act = getattr(self, "copy_texture_act", None)
        if copy_act is None:
            copy_act = QtGui.QAction(
                "Copy Texture (from Map / Face)",
                self,
                shortcut=QtGui.QKeySequence("Ctrl+Shift+C"),
            )
            copy_act.setShortcutContext(Qt.WindowShortcut)
            self.addAction(copy_act)
            self.copy_texture_act = copy_act
        else:
            copy_act.setText("Copy Texture (from Map / Face)")
            try:
                copy_act.triggered.disconnect()
            except Exception:
                pass
        copy_act.setToolTip(
            "Copy projected map texture or material from the selected map/GeoTIFF, building, or 3D model (Ctrl+Shift+C)"
        )
        copy_act.triggered.connect(lambda: (not _text_input_focused()) and self.copy_texture_from_selection())

        paste_act = getattr(self, "paste_texture_act", None)
        if paste_act is None:
            paste_act = QtGui.QAction(
                "Paste Texture (to Building / Model)",
                self,
                shortcut=QtGui.QKeySequence("Ctrl+Shift+V"),
            )
            paste_act.setShortcutContext(Qt.WindowShortcut)
            self.addAction(paste_act)
            self.paste_texture_act = paste_act
        else:
            paste_act.setText("Paste Texture (to Building / Model)")
            try:
                paste_act.triggered.disconnect()
            except Exception:
                pass
        paste_act.setToolTip(
            "Paste copied projected map texture or material onto selected buildings and/or 3D models (Ctrl+Shift+V)"
        )
        paste_act.triggered.connect(lambda: (not _text_input_focused()) and self.paste_texture_to_selection())

        self.retexture_map_act = QtGui.QAction(
            "Retexture Selected from Map (GeoTIFF / Map Plate)",
            self,
            toolTip="Automatically project the scene's GeoTIFF / ground photo or map plate onto selected buildings "
                    "and 3D models (MAPTEX)",
            triggered=lambda: self.retexture_selected_from_map(),
        )

        main_menu = getattr(self, "main_menu", None)
        if main_menu is not None:
            tools = next(
                (a.menu() for a in main_menu.actions()
                 if a.menu() is not None and a.text().replace("&", "") == "Tools"),
                None,
            )
            if tools is not None:
                existing = set(tools.actions())
                roofs_act = next(
                    (a for a in tools.actions() if "Roofs from the map" in a.text()),
                    None,
                )
                to_add = [a for a in (copy_act, paste_act, self.retexture_map_act) if a not in existing]
                if roofs_act is not None and to_add:
                    acts = tools.actions()
                    idx = acts.index(roofs_act)
                    after = acts[idx + 1] if idx + 1 < len(acts) else None
                    for a in to_add:
                        if after is not None:
                            tools.insertAction(after, a)
                        else:
                            tools.addAction(a)
                else:
                    for a in to_add:
                        tools.addAction(a)

    # ------------------------------------------------------------------ settings
    def map_paint_source(self) -> str:
        key = str(store.settings().value("map/paint_source", "satellite"))
        return key if key in SOURCES else "satellite"

    def set_map_paint_source(self, key: str):
        if key in SOURCES:
            store.settings().setValue("map/paint_source", key)

    def map_paint_ground(self) -> bool:
        return _flag(store.settings().value("map/paint_ground", True), True)

    def set_map_paint_ground(self, on: bool):
        store.settings().setValue("map/paint_ground", bool(on))

    def geotiff_auto_follow(self) -> bool:
        return bool(getattr(self.project, "auto_geotiff_follow", True))

    def set_geotiff_auto_follow(self, on: bool) -> None:
        on = bool(on)
        self.project.auto_geotiff_follow = on
        box = getattr(self, "geotiff_follow_box", None)
        if box is not None and box.isChecked() != on:
            box.blockSignals(True)
            box.setChecked(on)
            box.blockSignals(False)
        if on:
            updated = mtc.refresh_geotiff_textures(self.project)
            if updated and hasattr(self, "_after_model_change"):
                self._after_model_change()

    # ------------------------------------------------------------------ where the photo comes from
    def _map_place_key(self) -> str:
        offset = np.round(np.asarray(self.project.offset, float), 3).tolist()
        return repr(self.project.location.to_dict()) + repr(offset)

    def _map_fetcher(self):
        fetcher = getattr(self, "map_fetcher", None)  # the self-test's and tests' stand-in for the web
        if fetcher is not None:
            return fetcher
        if self._own_map_fetcher is None:  # its own queue: the Location dialog's map never drops these tiles
            self._own_map_fetcher = NetworkFetcher(self)
        return self._own_map_fetcher

    def _photo_at_hand(self, source: str, bounds):
        """A photo of *bounds* already here: the one fetched last, or the map's ground plate in the project."""
        photo = self._map_photos.get((source, self._map_place_key()))
        if photo is not None and photo.covers(bounds):
            return photo
        for m in self.project.models:
            if str(m.source) == mapphoto.SOURCE_PREFIX + source:
                photo = mapphoto.MapPhoto.from_plate(m)
                if photo is not None and photo.covers(bounds):
                    return photo
        return None

    def fetch_map_photo(self, bounds, source: str, done, what: str = "the map photo", again=None):
        """Fetch the tiles over the drawing's box *bounds* and call ``done(photo)`` with the MapPhoto. When the
        map has too little there, the user is told and *done* is not called. A fetch still under way is dropped; with
        *again* = (what it is for, a call) that call asks for it once more when this one is done. Raises
        LocationError / ValueError when the design has no usable place."""
        frame = GeoFrame(self.project.location, self.project.offset)
        info = SOURCES[source]
        job = mapphoto.plan_photo(frame, bounds, source, info["max_zoom"])
        dropped, self._photo_again = self._photo_again if self.map_paint_busy else None, again
        if dropped is not None:
            self._photo_waiting.append(dropped)
        self._photo_waiting = [w for w in self._photo_waiting if again is None or w[0] != again[0]]
        self._map_job_n += 1
        n = self._map_job_n
        keys = job.tiles()
        tiles, state, tried = {}, {"left": len(keys), "offline": False}, set()
        place = self._map_place_key()
        self.map_paint_busy = True
        self.statusBar().showMessage(f"Getting {what}: {len(keys)} map tiles…")

        def made(photo):
            if n != self._map_job_n:
                return
            self.map_paint_busy = False
            if photo.missing > 0.5:
                if state["offline"]:
                    msg = ("The map's photo of this place is not here: the internet is out of reach and the map has "
                           "not been seen here before (it keeps what it shows).")
                else:
                    msg = (f"The {info['name'].lower()} map sent no pictures for this place. Try the other map "
                           "(Satellite photo / Street map) or again later.")
                self._photo_waiting = []
                self.statusBar().showMessage(msg)
                self.error(msg)
                return
            self._map_photos = {k: v for k, v in self._map_photos.items() if k[0] != source}
            self._map_photos[(source, place)] = photo
            done(photo)
            while self._photo_waiting and not self.map_paint_busy:
                self._photo_waiting.pop(0)[1]()

        def ask(key):
            fetcher.tile(("map-paint", source, job.zoom) + key, job.url(info["url"], *key),
                         lambda data, offline: got(key, data, offline))

        def got(key, data, offline):
            if n != self._map_job_n:
                return
            if data is None and key not in tried:  # a tile that stalled or failed is asked for once more
                tried.add(key)
                ask(key)
                return
            tiles[key] = mapphoto.decode_tile(data)
            state["offline"] |= bool(offline) and data is None
            state["left"] -= 1
            if state["left"] > 0:
                if state["left"] % 6 == 0:
                    self.statusBar().showMessage(f"Getting {what}: {len(keys) - state['left']} of {len(keys)} "
                                                 "map tiles…")
                return
            self.run_task("Making the map photo…", lambda: mapphoto.sample_photo(frame, job, tiles), made)

        fetcher = self._map_fetcher()
        for key in keys:
            ask(key)

    def _with_map_photo(self, bounds, source: str, done, what: str, key) -> bool:
        """``done(photo)`` with the map's photo over *bounds*, the one at hand or else a fetched one. *key* tells what
        it is for: the same asked for again counts once. False when there is no usable place (the user is told)."""
        prj = self.project

        def ask() -> bool:
            if self.project is not prj:
                return False
            photo = self._photo_at_hand(source, bounds)
            if photo is not None:
                done(photo)
                return True
            try:
                self.fetch_map_photo(bounds, source, done, what, again=((id(prj), source, key), ask))
            except (LocationError, ValueError) as e:
                self.error(str(e))
                return False
            return True

        return ask()

    def _forget_photos_on_their_way(self):
        """New scene, or another file opened: what was clicked in the old one takes no photo any more."""
        self._map_job_n += 1
        self.map_paint_busy, self._photo_again, self._photo_waiting = False, None, []

    # ------------------------------------------------------------------ Roofs from the map
    def paint_roofs_from_map(self, ids=None, source: str | None = None, ground: bool | None = None, done=None,
                             note: str = "", walls: dict | None = None) -> bool:
        """Give roofs the map's picture of their place: the buildings *ids* (None: the selected ones, else all),
        from a local GeoTIFF / ground photo when one overlaps them (offline, instant, live-following), else from
        *source* ('satellite' or 'streets'; None: the Materials panel's choice), with *ground* the map is
        laid on the ground under them too, and the *walls* {building id: [face keys]} take it as paint_walls_from_map
        gives it. One undo step. True when it started (the tiles may still be coming)."""
        prj = self.project
        explicit_source = source if source in SOURCES else None
        local_grounds = [m for m in mtc.find_map_models(prj) if mtc.is_local_geotiff_model(m)]
        if not prj.location.is_set and not local_grounds:
            self.error(NEED_PLACE)
            return False
        if prj.building_mesh is None or not prj.buildings:
            self.error("Roofs from the map paints the roofs of buildings: draw one, or Find outlines and Build 3D "
                       "blocks in a scan.")
            return False
        if ids is None:
            ids = self._selected_building_ids() or [b.id for b in prj.buildings]
        asked = ("roofs", id(prj), tuple(ids), source, ground, repr(walls))

        def laid() -> list:
            return [m.id for m in prj.models if str(m.source).startswith(mapphoto.SOURCE_PREFIX)]

        def ask_again(before=laid()):  # (a map a newer click laid on the ground meanwhile stays there)
            left = [b.id for b in prj.buildings if b.id in wanted]
            if left and self.project is prj:
                self.paint_roofs_from_map(left, source, ground if laid() == before else False, done, note, walls)

        again = asked, ask_again
        wanted, locked = {int(i) for i in ids}, prj.locked_items()[0]
        blds = [b for b in prj.buildings if b.id in wanted and b.id not in locked]
        if not blds:
            self.error("Those buildings are on a locked layer: unlock it to paint their roofs.")
            return False

        # Offline-first: prioritize overlapping local GeoTIFF / ground-photo models over online tiles
        # (unless caller explicitly requested Street map while an online location is set).
        if local_grounds and (explicit_source != "streets" or not prj.location.is_set):
            samples = [s for s in (mtc.sample_from_ground_model(m) for m in local_grounds) if s is not None]
            if samples:
                overlapping = []
                for b in blds:
                    bb = mtc._building_roof_bounds(b)
                    if bb is not None and any(s.overlap_area(bb) > 0.0 for s in samples):
                        overlapping.append((b, bb))
                if overlapping and (len(overlapping) == len(blds) or not prj.location.is_set):
                    prj.checkpoint()
                    painted = 0
                    for b, bb in overlapping:
                        chosen = mtc._best_sample_for_bounds(samples, bb)
                        if mtc.apply_sample_to_building(prj, b.id, chosen, surface="roof", checkpoint=False,
                                                        follow=True):
                            painted += 1
                    if painted:
                        self._after_model_change()
                        follow_note = " (live-following)" if self.geotiff_auto_follow() else ""
                        msg = (f"Painted {painted} roof{'s' if painted != 1 else ''} from GeoTIFF{follow_note}"
                               f"{note} (Ctrl+Z to undo)")
                        self.statusBar().showMessage(msg)
                        if hasattr(self, "cmd_bar"):
                            self.cmd_bar.log(msg)
                        res = {"roofs": painted, "plate": None, "source": "geotiff"}
                        if walls:
                            self.paint_walls_from_map(walls, source, checkpoint=False, roofs=painted)
                        if done is not None:
                            done(res)
                        return True

        if not prj.location.is_set:
            self.error(NEED_PLACE)
            return False
        source = explicit_source if explicit_source is not None else self.map_paint_source()
        ground = self.map_paint_ground() if ground is None else bool(ground)
        margin = mapphoto.GROUND_MARGIN if ground else mapphoto.EDGE
        places = [mp.wall_place(prj, i) for i in walls or ()]  # (one photo for the roofs and the walls)
        bounds = mapphoto.site_bounds([b.polygon for b in blds] + [shapely.box(*p) for p in places if p], margin)

        def paint(photo):
            now = {b.id: b for b in prj.buildings}  # as they are when the tiles have come
            here = [now[b.id] for b in blds if b.id in now]
            if not here:
                return
            roofs = {b.id: photo.roof_texture(b.polygon.bounds) for b in here}
            # 1 cm over the lowest floor: over the view's ground surface and grid (2 and 1 cm under it)
            plate = (photo, min([prj.ground_z()] + [b.base_z for b in here]) + 0.01) if ground else None
            res = mapphoto.apply_map_photo(prj, roofs, photo.name, plate)
            self._after_model_change()
            self._map_material_thumb(photo)
            what = (f"the roof of building #{here[0].id}" if len(roofs) == 1 and not ground
                    else f"{len(roofs)} roof{'s' if len(roofs) != 1 else ''}")
            msg = (f"Painted {what} with the {photo.name.lower()} of the place"
                   + (" and laid the map on the ground" if plate else "") + f"{note} (Ctrl+Z to undo) · "
                   + SOURCES[source]["credit"])
            self.statusBar().showMessage(msg)
            self.cmd_bar.log(msg)
            if walls:
                self.paint_walls_from_map(walls, source, checkpoint=False, roofs=len(roofs))
            if done is not None:
                done(res)

        photo = self._photo_at_hand(source, bounds)
        if photo is not None:
            paint(photo)
            return True
        try:
            self.fetch_map_photo(bounds, source, paint,
                                 what=f"the {SOURCES[source]['name'].lower()} map for {len(blds)} roof"
                                      + ("s" if len(blds) != 1 else ""), again=again)
        except (LocationError, ValueError) as e:
            self.error(str(e))
            return False
        return True

    def paint_walls_from_map(self, faces: dict, source: str | None = None, checkpoint: bool = True, mids=(),
                             roofs: int = 0) -> bool:
        """The map's photo on the building walls *faces* {building id: [face keys]}, each taking the photo of its
        building's place and keeping it (map_piece.py), and on the 3D models *mids*. It comes from where the roofs'
        does (paint_roofs_from_map): each place its own GeoTIFF or ground photo when all lie on one, else the map
        *source*. One undo step (of the caller's, without *checkpoint*, when the photo is here already; it has painted
        *roofs* roofs). True when it started: the tiles may still be coming."""
        prj = self.project
        held = prj.locked_items()
        walls = {int(i): list(fks) for i, fks in faces.items() if fks and i not in held[0]}
        mids = [int(m) for m in mids if m not in held[1]]

        def places() -> dict:
            """{(building id, None) or (None, model id): the box of the photo it takes}, as they stand now."""
            at = {(i, None): mp.wall_place(prj, i) for i in walls}
            at.update({(None, m): mtc._model_xy_bounds(prj.model(m)) for m in mids})
            return {k: box for k, box in at.items() if box is not None}

        def paint(chosen: dict, step: bool, credit: str = "") -> bool:
            """Lay the photos *chosen* {place: sample} on: one undo step, or none of their own without *step*."""
            by = {}
            for (bid, mid), s in chosen.items():
                _s, there, models = by.setdefault(id(s), (s, {}, []))
                if mid is None:
                    there[bid] = walls[bid]
                else:
                    models.append(mid)
            n = k = 0
            with _OneStep(prj) if step and (len(by) > 1 or mids) else contextlib.nullcontext():
                for s, there, models in by.values():
                    a, b = self.paste_place_on(there, s, models, checkpoint=step)
                    n, k = n + a, k + b
            if not (n or k):
                return False
            on = ([f"{roofs} roof{'s' if roofs != 1 else ''}"] if roofs else [])
            on += [self._walls_said({i: walls[i] for i, _m in chosen if i is not None})] if n else []
            on += [f"{k} 3D model{'s' if k != 1 else ''}"] if k else []
            names = ", ".join(dict.fromkeys(s.label for s, *_ in by.values()))
            self.statusBar().showMessage(f"Pasted {names} on {' and '.join(on)} (Ctrl+Z to undo){credit}")
            return True

        boxes = places()
        if not boxes:
            if any(fks and i in held[0] for i, fks in faces.items()):
                self.error("Those buildings are locked: unlock them (or their layer) to paint their walls.")
            else:
                self.statusBar().showMessage(NO_BARE_WALL)
            return False
        if source != "streets" or not prj.location.is_set:
            local = [s for s in (mtc.sample_from_ground_model(m) for m in mtc.find_map_models(prj)
                                 if mtc.is_local_geotiff_model(m)) if s is not None]
            own = {k: [s for s in local if s.overlap_area(box) > 0.0] for k, box in boxes.items()}
            if any(own.values()) and (all(own.values()) or not prj.location.is_set):
                return paint({k: mtc._best_sample_for_bounds(s, boxes[k]) for k, s in own.items() if s}, checkpoint)
        source = source if source in SOURCES else self.map_paint_source()

        def online(photo, step: bool = True) -> bool:
            """The internet's *photo* on what still lies on it (the tiles take a while). True when it went on."""
            if self.project is not prj:
                return False  # another design was opened meanwhile
            s = mtc.sample_from_map_photo(photo)
            on = {k: s for k, box in places().items() if s is not None and s.overlap_area(box) > 0.0}
            if not on:
                self.statusBar().showMessage("Nothing was painted: it was moved before the map's photo came. "
                                             "Click it again")
                return False
            return paint(on, step, f" · {SOURCES[source]['credit']}")

        bounds = mapphoto.site_bounds([shapely.box(*box) for box in boxes.values()], 0.0)
        photo = self._photo_at_hand(source, bounds)
        if photo is not None:
            return online(photo, checkpoint)
        if not prj.location.is_set:
            self.error(NEED_PLACE)
            return False
        asked = ("walls", id(prj), repr(walls), tuple(mids), source)
        again = asked, lambda: self.project is prj and self.paint_walls_from_map(walls, source, mids=mids)

        def came(photo):  # (a step of its own: whatever the caller did may be undone by now)
            self._map_material_thumb(photo)
            online(photo)

        e = mapphoto.EDGE
        try:
            self.fetch_map_photo((bounds[0] - e, bounds[1] - e, bounds[2] + e, bounds[3] + e), source, came,
                                 what=f"the {SOURCES[source]['name'].lower()} map for the walls", again=again)
        except (LocationError, ValueError) as err:
            self.error(str(err))
            return False
        return True

    def _cmd_maproofs(self):
        self.paint_roofs_from_map()

    def map_on_ground(self) -> bool:
        """True while a map plate is shown, or your own photo locked in its place, which is the map then
        (ui/maplayer.py): the view leaves out its ground grid, which would show through."""
        prj = self.project
        if hasattr(self, "_own_photo_map") and self._own_photo_map():
            return True
        plates = [m.id for m in prj.models if str(m.source).startswith(mapphoto.SOURCE_PREFIX)]
        if not plates:
            return False
        hidden = set(getattr(self, "hidden_models", ())) | set(prj.hidden_items()[1])
        return any(i not in hidden for i in plates)

    # ------------------------------------------------------------------ the Paint Bucket
    def _alt_held(self) -> bool:
        return bool(QtWidgets.QApplication.keyboardModifiers() & Qt.AltModifier)

    def map_material_chosen(self) -> str | None:
        """'satellite' / 'streets' when the current material is a map, else None."""
        return MAP_MATERIALS.get(self.t_source.currentText())

    def _active_projected_sample(self) -> mtc.MapTextureSample | None:
        """The copied projected map sample when it is actively loaded on the Paint Bucket."""
        sample = getattr(self, "_copied_texture", None)
        if getattr(self, "_paint_projected_active", False) and sample is not None and sample.is_projected:
            return sample
        return None

    def is_projected_map_paint_active(self) -> bool:
        """True when Paint Bucket clicks should project map pixels (copied GeoTIFF/plate OR online map material)."""
        return self._active_projected_sample() is not None or self.map_material_chosen() is not None

    def set_sample_pick_mode(self, on: bool, *, quiet: bool = False) -> bool:
        """Toggle one-click Eyedropper mode for Paint Bucket (no need to remember Alt+Click)."""
        on = bool(on)
        if on and getattr(self, "click_mode", None) != "paint" and hasattr(self, "set_mode"):
            self.set_mode("paint")
        self._sample_pick_mode = on
        self._sync_copied_texture_ui()
        if not quiet:
            if on:
                msg = ("Eyedropper on · click any Map, GeoTIFF, building face, or 3D model to copy its texture "
                       "(then click a building or 3D model to paste)")
                self.statusBar().showMessage(msg)
                if hasattr(self, "_hint"):
                    self._hint(msg)
            else:
                if hasattr(self, "_hint") and getattr(self, "click_mode", None) == "paint":
                    self._hint("paint")
        return self._sample_pick_mode

    def _ground_map_hit_at(self, x, y):
        """Fallback raycast onto visible ground map / GeoTIFF models (even inside locked or faded groups)."""
        prj = self.project
        ground_models = mtc.find_ground_map_models(prj)
        if not ground_models:
            return None
        hidden_m = set(getattr(self, "hidden_models", ()))
        visible = [m for m in ground_models if m.id not in hidden_m]
        if not visible:
            return None
        try:
            if hasattr(self, "_in_plan") and self._in_plan(x, y):
                p = self._ground_point(x, y)
                if p is None:
                    return None
                for m in visible:
                    lo, hi = m.bounds()
                    if lo[0] - 1e-4 <= p[0] <= hi[0] + 1e-4 and lo[1] - 1e-4 <= p[1] <= hi[1] + 1e-4:
                        return {
                            "bid": None,
                            "mid": m.id,
                            "pos": np.array([float(p[0]), float(p[1]), float(lo[2])], dtype=float),
                            "normal": np.array([0.0, 0.0, 1.0], dtype=float),
                            "obj": None,
                            "cell": None,
                            "part": 0,
                            "roof": False,
                        }
                return None
            origin, direction = self._display_ray(x, y)
        except Exception:
            return None
        if abs(float(direction[2])) < 1e-9:
            return None
        for m in visible:
            lo, hi = m.bounds()
            z = 0.5 * (float(lo[2]) + float(hi[2]))
            t = (z - float(origin[2])) / float(direction[2])
            if t < 0:
                continue
            pt = origin + t * direction
            if lo[0] - 1e-4 <= pt[0] <= hi[0] + 1e-4 and lo[1] - 1e-4 <= pt[1] <= hi[1] + 1e-4:
                return {
                    "bid": None,
                    "mid": m.id,
                    "pos": np.asarray(pt, dtype=float),
                    "normal": np.array([0.0, 0.0, 1.0], dtype=float),
                    "obj": None,
                    "cell": None,
                    "part": 0,
                    "roof": False,
                }
        return None

    def _selection_with_groups(self) -> tuple[list[int], list[int]]:
        """Selected building and model IDs, expanding any selected groups (including locked ground-photo groups)."""
        bids = list(self._selected_building_ids()) if hasattr(self, "_selected_building_ids") else []
        mids = list(sorted(getattr(self, "selected_models", set())))
        seen_b, seen_m = set(bids), set(mids)
        if hasattr(self, "selected_group_ids"):
            for gid in self.selected_group_ids():
                gb, gm = self.project.group_items(gid)
                for bid in sorted(gb):
                    if bid not in seen_b:
                        seen_b.add(bid)
                        bids.append(bid)
                for mid in sorted(gm):
                    if mid not in seen_m:
                        seen_m.add(mid)
                        mids.append(mid)
        return bids, mids

    def _activate_copied_sample(self, sample: mtc.MapTextureSample, *, sync_bucket: bool = True) -> None:
        """Store *sample* in self._copied_texture and synchronize Paint Bucket + Materials UI."""
        self._copied_texture = sample
        if sample.is_projected:
            if sync_bucket:
                if sample.source_key in mapphoto.NAMES:
                    map_name = mapphoto.NAMES[sample.source_key]
                    self._set_material(map_name)
                elif sample.image is not None:
                    self._set_material(sample.label, sample.image, sample.tile)
            self._paint_projected_active = True
            if sample.source_key in mapphoto.NAMES and sample.image is not None:
                self._map_material_thumb_image(mapphoto.NAMES[sample.source_key], sample.image)
            note = getattr(self, "mat_note", None)
            if note is not None:
                note.setText(
                    f"Projected map from {sample.label} · click any wall, roof or 3D model to paste "
                    "(Ctrl+Shift+V pastes to selection)."
                )
        else:
            self._paint_projected_active = False
            if sync_bucket:
                if sample.kind == "material" and sample.image is not None:
                    self._set_material(sample.label, sample.image, sample.tile, fit=sample.fit)
                elif sample.color is not None:
                    self._set_colour_material(sample.color)
        self._sync_copied_texture_ui()

    def _sample_from_current_bucket(self, name: str, *, color=None) -> mtc.MapTextureSample | None:
        """Build a non-projected MapTextureSample matching the Paint Bucket's current material."""
        tile = (
            max(float(self.t_w.value()), 0.001) if hasattr(self, "t_w") else 2.0,
            max(float(self.t_h.value()), 0.001) if hasattr(self, "t_h") else 2.0,
        )
        if color is not None:
            rgb = tuple(int(c) for c in list(color)[:3])
            return mtc.MapTextureSample(kind="color", label=name, image=None, tile=tile, color=rgb)
        mat = self._current_material() if hasattr(self, "_current_material") else None
        if mat is not None:
            mname, img = mat
            return mtc.MapTextureSample(
                kind="material",
                label=str(name or mname),
                image=np.ascontiguousarray(np.asarray(img)[..., :3], dtype=np.uint8),
                tile=tile,
                fit=bool(self._paint_fits()),
            )
        return None

    def _apply_projected_to_targets(
        self,
        sample: mtc.MapTextureSample,
        bids: list[int],
        mids: list[int],
        *,
        part_index: int | None = None,
        all_parts: bool = False,
        note: str = "",
    ) -> bool:
        """Apply a projected MapTextureSample onto building(s) and/or 3D model(s) in one undo step."""
        prj = self.project
        if not bids and len(mids) == 1:
            mid = mids[0]
            m = prj.model(mid)
            if m is None:
                return False
            if not mtc.apply_sample_to_model(prj, mid, sample, part_index=part_index, all_parts=all_parts,
                                             checkpoint=True):
                self._hint("That 3D model is on a locked layer or locked group: unlock it to paste a texture.")
                return False
            self._after_model_change()
            part_note = (f" (part {int(part_index) + 1} · Shift+click pastes whole model)"
                         if not all_parts and part_index is not None and len(m.parts) > 1 else "")
            msg = f"Projected '{sample.label}' onto '{m.name}'{part_note} (Ctrl+Z to undo)"
            self.statusBar().showMessage(msg)
            if hasattr(self, "cmd_bar"):
                self.cmd_bar.log(msg)
            return True

        res = mtc.apply_sample_to_selection(prj, bids=bids, mids=mids, sample=sample, surface="roof", checkpoint=True)
        if res["buildings"] == 0 and res["models"] == 0:
            self._hint("Those objects are locked: unlock their layer or group to paste the map texture.")
            return False
        self._after_model_change()
        bits = []
        if res["buildings"]:
            if res["buildings"] == 1 and len(bids) == 1 and not res["models"]:
                bits.append(f"the roof of building #{bids[0]}")
            else:
                nb = res["buildings"]
                bits.append(f"{nb} roof{'s' if nb != 1 else ''}")
        if res["models"]:
            nm = res["models"]
            bits.append(f"{nm} 3D model{'s' if nm != 1 else ''}")
        msg = f"Projected '{sample.label}' onto {' and '.join(bits)}{note} (Ctrl+Z to undo)"
        roofs = {b: prj.building_textures.get(b, {}).get("roof") for b in bids}
        roofs = {b: t for b, t in roofs.items() if t is not None}
        self._pm_last_roofs = (sample, roofs) if roofs else None
        if roofs:
            msg += " · not the right part of the photo? click that roof in the photo"
        self.statusBar().showMessage(msg)
        if hasattr(self, "cmd_bar"):
            self.cmd_bar.log(msg)
        return True

    def _wall_hit(self, hit):
        """The key of the building wall *hit* is on (a _model_hit result), else None."""
        if hit is None or hit.get("mid") is not None or hit.get("bid") is None:
            return None
        prj, bid = self.project, int(hit["bid"])
        fk = hit.get("face_key") or prj.face_key_at(bid, hit["pos"], hit["normal"],
                                                    roof_part=bool(hit.get("roof", False)))
        return fk if fk and prj._face_key_kind(bid, fk) == "walls" else None

    def _walls_clicked(self, hit, ids) -> dict:
        """{building id: [wall faces]} a map goes on after a click on a wall: that wall; in a closed group (its
        buildings: *ids*) every wall with no paint of its own. {} when the click is not on a wall."""
        fk = self._wall_hit(hit)
        if fk is None:
            return {}
        if not self._ig_closed_target(hit):
            return {int(hit["bid"]): [fk]}
        prj = self.project
        return {int(b): [k for k, kind in prj.building_face_keys(int(b))
                         if kind == "walls" and k not in prj.building_face_textures.get(int(b), {})] for b in ids}

    def _paint_click_on_photo(self, m, hit) -> bool:
        """A click on a photo with Paint is never nothing. Right after roofs took this photo, they take the part of it
        around the spot clicked (the photo's own roof, when the drawn building stands beside it: a user's video of
        18 December); otherwise the photo is taken as the paint, as Alt+click takes it."""
        prj = self.project
        sample = self._active_projected_sample()
        last = getattr(self, "_pm_last_roofs", None)
        if (last is None or sample is None or last[0] is not sample or hit.get("pos") is None
                or sample.source_key != mtc.ground_model_key(m)):
            return self.sample_material(hit)
        locked = prj.locked_items()[0] if hasattr(prj, "locked_items") else set()
        roofs = [b for b, t in last[1].items()
                 if prj.building_textures.get(b, {}).get("roof") is t and b not in locked]  # still as painted
        boxes = [bb for bb in (mtc._building_roof_bounds(prj.building(b)) for b in roofs) if bb is not None]
        if not boxes:
            return self.sample_material(hit)
        cx = (min(bb[0] for bb in boxes) + max(bb[2] for bb in boxes)) / 2.0
        cy = (min(bb[1] for bb in boxes) + max(bb[3] for bb in boxes)) / 2.0
        off = (float(hit["pos"][0]) - cx, float(hit["pos"][1]) - cy)  # the spot clicked comes to the roofs' middle
        prj.checkpoint()
        put = {}
        for b in roofs:
            if mtc.apply_sample_to_building(prj, b, sample, "roof", checkpoint=False, offset=off):
                put[b] = prj.building_textures[b]["roof"]
        self._pm_last_roofs = (sample, put)
        self._after_model_change()
        what = f"The roof of building #{roofs[0]}" if len(put) == 1 else f"{len(put)} roofs"
        msg = (f"{what} now shows the photo around the spot you clicked · click the photo again to move it "
               "(Ctrl+Z to undo)")
        self.statusBar().showMessage(msg)
        if hasattr(self, "cmd_bar"):
            self.cmd_bar.log(msg)
        return True

    def _paint_map_click(self, hit) -> bool:
        sample = self._active_projected_sample()
        source = self.map_material_chosen()
        if sample is None and source is None:
            return False
        if hit is None:
            self._hint("Click a wall, a roof or a 3D model to put the map texture on it")
            return False

        prj = self.project
        if hit.get("mid") is not None:
            m = prj.model(hit["mid"])
            if m is None:
                return False
            if mtc.is_ground_map_model(m):
                return self._paint_click_on_photo(m, hit)

            shift = self._shift_held()
            hb, hm = ([], [m.id])
            if prj.groups:
                hb, hm = self._hit_items(None, m.id)
                hb = sorted(hb)
                hm = [i for i in sorted(hm) if not mtc.is_ground_map_model(prj.model(i))]
                if not hb and not hm:
                    hm = [m.id]
            single_model = (not hb and hm == [m.id])
            all_parts = (not single_model) or shift or len(m.parts) <= 1 or hit.get("part") is None
            part_idx = None if all_parts else hit.get("part")

            # Compute target XY bounds to check local coverage
            t_bounds = mtc._model_xy_bounds(m, None if all_parts else [int(part_idx)])
            if not single_model:
                xs0, ys0, xs1, ys1 = [], [], [], []
                for bid in hb:
                    bb = mtc._building_roof_bounds(prj.building(bid))
                    if bb is not None:
                        xs0.append(bb[0]); ys0.append(bb[1]); xs1.append(bb[2]); ys1.append(bb[3])
                for mid in hm:
                    mb = mtc._model_xy_bounds(prj.model(mid))
                    if mb is not None:
                        xs0.append(mb[0]); ys0.append(mb[1]); xs1.append(mb[2]); ys1.append(mb[3])
                if xs0:
                    t_bounds = (min(xs0), min(ys0), max(xs1), max(ys1))

            # 1. Offline / sampled GeoTIFF or ground plate
            if sample is not None and sample.is_projected:
                is_online_source = source is not None and sample.source_key == source and source in SOURCES
                if not is_online_source or (t_bounds is not None and sample.covers_xy(t_bounds)) or not prj.location.is_set:
                    return self._apply_projected_to_targets(sample, hb, hm, part_index=part_idx, all_parts=all_parts)

            # 2. Online map material ("Satellite photo" / "Street map") onto 3D model
            if source is not None and t_bounds is not None:
                photo = self._photo_at_hand(source, t_bounds)
                if photo is not None:
                    s = mtc.sample_from_map_photo(photo)
                    if s is not None:
                        return self._apply_projected_to_targets(s, hb, hm, part_index=part_idx, all_parts=all_parts)
                if prj.location.is_set:
                    pad = mapphoto.EDGE
                    fetch_bounds = (t_bounds[0] - pad, t_bounds[1] - pad, t_bounds[2] + pad, t_bounds[3] + pad)

                    def _apply_fetched(fetched_photo):
                        s = mtc.sample_from_map_photo(fetched_photo)
                        if s is not None:
                            self._map_material_thumb(fetched_photo)
                            self._apply_projected_to_targets(s, hb, hm, part_index=part_idx, all_parts=all_parts)

                    self.set_map_paint_source(source)
                    return self._with_map_photo(fetch_bounds, source, _apply_fetched,
                                                f"the {SOURCES[source]['name'].lower()} map for {m.name}",
                                                ("models", tuple(hb), tuple(hm), part_idx, all_parts))
                # No online location: fall back to any local GeoTIFF / ground photo in the scene
                grounds = mtc.find_ground_map_models(prj)
                if grounds:
                    s = mtc.sample_from_ground_model(grounds[0])
                    if s is not None:
                        return self._apply_projected_to_targets(s, hb, hm, part_index=part_idx, all_parts=all_parts)
                self.error(NEED_PLACE)
                return False
            return False

        bid = hit.get("bid")
        if bid is None:
            self._hint("Click a wall, a roof or a 3D model to put the map texture on it")
            return False
        ids = [bid]
        mids_in_group = []
        if prj.groups:  # a closed group takes it on every roof (and model), as other materials
            hb, hm = self._hit_items(bid, None)
            ids = sorted(hb) or ids
            mids_in_group = [i for i in sorted(hm) if not mtc.is_ground_map_model(prj.model(i))]
        walls = self._walls_clicked(hit, ids)
        if walls:  # (what has its own material keeps it, a 3D model as a wall)
            mids_in_group = self._mpc_plain_models(mids_in_group)
        note = "" if hit["normal"][2] > 0.5 else " (a photo from above shows roofs, so the roof took it)"

        if walls and not any(walls.values()) and not mids_in_group:
            self.statusBar().showMessage(NO_BARE_WALL)
            return True

        if sample is not None and sample.is_projected:
            b_bounds = None
            xs0, ys0, xs1, ys1 = [], [], [], []
            for i in ids:
                bb = mtc._building_roof_bounds(prj.building(i))
                if bb is not None:
                    xs0.append(bb[0]); ys0.append(bb[1]); xs1.append(bb[2]); ys1.append(bb[3])
            if xs0:
                b_bounds = (min(xs0), min(ys0), max(xs1), max(ys1))
            is_online_source = source is not None and sample.source_key == source and source in SOURCES
            if not is_online_source or (b_bounds is not None and sample.covers_xy(b_bounds)) or not prj.location.is_set:
                if walls:
                    return any(self.paste_place_on(walls, sample, mids_in_group))
                return self._apply_projected_to_targets(sample, ids, mids_in_group, note=note)

        if source is not None:
            self.set_map_paint_source(source)
            if walls:
                return self.paint_walls_from_map(walls, source, mids=mids_in_group)
            return self.paint_roofs_from_map(ids, source, ground=False, note=note)
        return False

    def sample_at(self, x, y) -> bool:
        """SketchUp's Sample Paint (Alt+click or Eyedropper with Paint Bucket) at display coordinates (x, y)."""
        hit = self._model_hit(x, y)
        if hit is None:
            hit = self._ground_map_hit_at(x, y)
        return self.sample_material(hit)

    def sample_material(self, hit) -> bool:
        """Take the material of the face *hit* (a _model_hit result) as the current one, staying in Paint."""
        from ..project import KIND_NAMES
        from ..texturing import PRESETS

        prj = self.project
        if hit is None:
            self._hint("Alt+click a map, wall, roof or 3D model to copy its texture")
            return False
        name = None
        sampled_color = None
        if hit.get("mid") is not None:
            m = prj.model(hit["mid"])
            if m is None:
                return False
            if mtc.is_ground_map_model(m):
                # the map itself: each roof clicked next takes the photo of its own place, glued so it stays when
                # the building moves (the owner's picture of 18 December); Copy Map Piece copies a chosen piece
                if hasattr(self, "copy_map_whole") and self.copy_map_whole(m):
                    return True
                sample = mtc.sample_from_ground_model(m)
                if sample is not None:
                    self._activate_copied_sample(sample, sync_bucket=True)
                    msg = (f"Copied projected map texture from {sample.label} · click any wall, roof or 3D model "
                           "to paste it (Ctrl+Shift+V pastes to selection)")
                    self.statusBar().showMessage(msg)
                    if hasattr(self, "cmd_bar"):
                        self.cmd_bar.log(msg)
                    return True
            if str(m.source).startswith(mapphoto.SOURCE_PREFIX):
                name = self._set_material(mapphoto.NAMES.get(m.source[len(mapphoto.SOURCE_PREFIX):], "Satellite photo"))
            elif m.color is not None:
                sampled_color = m.color
                name = self._set_colour_material(m.color)
            else:
                name = self._sample_model_part(m, hit)
                k = hit.get("part")
                part = m.parts[k] if (k is not None and 0 <= k < len(m.parts)) else (m.parts[0] if m.parts else None)
                if part is not None and part.image is None and part.color is not None:
                    sampled_color = part.color
        elif hit.get("bid") is not None:
            bid = int(hit["bid"])
            roof_part = bool(hit.get("roof", False))
            fk = hit.get("face_key") or prj.face_key_at(bid, hit["pos"], hit["normal"], roof_part=roof_part)
            kind = prj._face_key_kind(bid, fk) if fk else prj.surface_kind_at(bid, hit["pos"], hit["normal"])
            tex = prj.face_texture_at(bid, hit["pos"], hit["normal"], roof_part=roof_part, face_key=fk)
            name = self._sample_photo(hit)  # a photo stuck on the wall is what shows there: take that
            if name is not None:
                pass
            elif tex is None:
                code = {v: k for k, v in KIND_NAMES.items()}[kind]
                sampled_color = prj.colors.get(code, (200, 200, 200))
                name = self._set_colour_material(sampled_color)
            elif mapphoto.material_source(tex.name):
                src_key = mapphoto.material_source(tex.name)
                name = self._set_material(mapphoto.NAMES[src_key])
                for gm in mtc.find_ground_map_models(prj):
                    if str(gm.source) == mapphoto.SOURCE_PREFIX + src_key:
                        gs = mtc.sample_from_ground_model(gm)
                        if gs is not None:
                            self._activate_copied_sample(gs, sync_bucket=False)
                            break
            elif tex.name in PRESETS:
                name = self._set_material(tex.name, tile=(tex.tile_w, tex.tile_h))
            else:
                name = self._set_material(tex.name or "Sampled", np.asarray(tex.image), (tex.tile_w, tex.tile_h))
        elif hit.get("obj") is not None:  # the opened scan's own textured surface
            name = self._copy_surface(hit, "the scan")
        if name is None:
            self._hint("Alt+click a map, wall, roof or 3D model to copy its texture")
            return False

        # Store non-projected sample in self._copied_texture so Ctrl+Shift+V / Paste works seamlessly across
        # buildings AND 3D models.
        if not (self._copied_texture is not None and self._copied_texture.is_projected and self._paint_projected_active):
            self._paint_projected_active = False
            sample = self._sample_from_current_bucket(name, color=sampled_color)
            if sample is not None:
                self._copied_texture = sample
                self._sync_copied_texture_ui()

        fits = " · it fits each part of a model you click" if self._paint_fits() else ""
        self.statusBar().showMessage(f"Took {name} · click faces to paint with it{fits} (Alt+click takes another)")
        return True

    def copy_texture_from_selection(self, *, allow_pick: bool = False) -> bool:
        """Copy texture/projected map from the selected ground map/GeoTIFF, 3D model, or building (Ctrl+Shift+C).

        When *allow_pick* is True (e.g. clicking 'Copy from Map / Face'), toggles Eyedropper pick mode if nothing is
        selected (or turns Eyedropper mode off if it was already active).
        """
        if allow_pick and getattr(self, "_sample_pick_mode", False):
            self.set_sample_pick_mode(False)
            return False

        prj = self.project
        bids, mids = self._selection_with_groups()

        # 1. Selected ground map / GeoTIFF (even inside a locked group!)
        for mid in mids:
            m = prj.model(mid)
            if m is not None and mtc.is_ground_map_model(m):
                sample = mtc.sample_from_ground_model(m)
                if sample is not None:
                    self._sample_pick_mode = False
                    self._activate_copied_sample(sample, sync_bucket=True)
                    msg = (f"Copied projected map texture from {sample.label} · click any wall, roof or 3D model "
                           "to paste it (Ctrl+Shift+V pastes to selection)")
                    self.statusBar().showMessage(msg)
                    if hasattr(self, "cmd_bar"):
                        self.cmd_bar.log(msg)
                    return True

        # 2. Selected regular 3D model
        for mid in mids:
            m = prj.model(mid)
            if m is not None:
                sample = mtc.sample_from_model(m)
                if sample is not None:
                    self._sample_pick_mode = False
                    self._activate_copied_sample(sample, sync_bucket=True)
                    if hasattr(self, "copy_model_texture"):
                        try:
                            self.copy_model_texture(mid=m.id)
                        except Exception:
                            pass
                    msg = (f"Copied texture '{sample.label}' from '{m.name}' · select buildings or 3D models and "
                           "press Ctrl+Shift+V to paste")
                    self.statusBar().showMessage(msg)
                    return True

        # 3. Selected building (prefer roof if textured, else walls, else per-face painted surface, else roof default)
        if bids:
            bid = bids[0]
            btex = prj.building_textures.get(int(bid), {})
            if "roof" in btex:
                surf = "roof"
            elif "walls" in btex:
                surf = "walls"
            else:
                ftex = getattr(prj, "building_face_textures", {}).get(int(bid), {})
                surf = "roof"
                if ftex:
                    kinds = [prj._face_key_kind(int(bid), fk) for fk in ftex]
                    surf = "roof" if "roof" in kinds else ("walls" if "walls" in kinds else "roof")
            sample = mtc.sample_from_building(prj, bid, surface=surf)
            if sample is not None:
                self._sample_pick_mode = False
                self._activate_copied_sample(sample, sync_bucket=True)
                msg = (f"Copied texture '{sample.label}' from building #{bid} · select buildings or 3D models and "
                       "press Ctrl+Shift+V to paste")
                self.statusBar().showMessage(msg)
                return True

        # 4. Nothing selected -> Eyedropper pick mode if allow_pick, else auto-copy ground map if one exists
        if allow_pick:
            return self.set_sample_pick_mode(True)

        grounds = mtc.find_ground_map_models(prj)
        if grounds:
            sample = mtc.sample_from_ground_model(grounds[0])
            if sample is not None:
                self._sample_pick_mode = False
                self._activate_copied_sample(sample, sync_bucket=True)
                msg = (f"Copied projected map texture from {sample.label} · click any wall, roof or 3D model "
                       "to paste it (Ctrl+Shift+V pastes to selection)")
                self.statusBar().showMessage(msg)
                if hasattr(self, "cmd_bar"):
                    self.cmd_bar.log(msg)
                return True

        if hasattr(self, "copy_model_texture"):
            return self.copy_model_texture()
        self.statusBar().showMessage("Select a map, building, or 3D model first — or Alt+Click with Paint Bucket (B)")
        return False

    def paste_texture_to_selection(self, bids=None, mids=None, *, surface: str = "roof") -> bool:
        """Paste the copied texture (projected map, material, or colour) onto selected buildings & 3D models (Ctrl+Shift+V)."""
        if bids is None and mids is None:
            bids, mids = self._selection_with_groups()
        else:
            bids = list(bids or ())
            mids = list(mids or ())

        sample = getattr(self, "_copied_texture", None)
        if sample is not None:
            # Prefer a brand-new external OS clipboard image (screenshot / browser Copy image) if one arrived
            if hasattr(self, "_clipboard_image_texture") and mids and not bids:
                try:
                    ext_tex, _ = self._clipboard_image_texture(only_if_new=True)
                except Exception:
                    ext_tex = None
                if ext_tex is not None and hasattr(self, "paste_model_texture"):
                    return self.paste_model_texture(mids)

            if not bids and not mids:
                self.statusBar().showMessage("Point at a building or 3D model, or select some, then Paste Texture (Ctrl+Shift+V)")
                return False

            res = mtc.apply_sample_to_selection(self.project, bids=bids, mids=mids, sample=sample,
                                                surface=surface, checkpoint=True)
            if res["buildings"] == 0 and res["models"] == 0:
                self.statusBar().showMessage("Nothing could be pasted: select an unlocked building or 3D model (not the map itself)")
                return False
            self._after_model_change()
            self._sync_copied_texture_ui()
            if hasattr(self, "_sync_model_texture_ui"):
                self._sync_model_texture_ui()
            parts = []
            if res["buildings"]:
                nb = res["buildings"]
                parts.append(f"{nb} building{'s' if nb != 1 else ''}")
            if res["models"]:
                nm = res["models"]
                parts.append(f"{nm} 3D model{'s' if nm != 1 else ''}")
            verb = "Projected map texture" if sample.is_projected else "Pasted texture"
            msg = f"{verb} '{sample.label}' onto {' and '.join(parts)} (Ctrl+Z to undo)"
            self.statusBar().showMessage(msg)
            if hasattr(self, "cmd_bar"):
                self.cmd_bar.log(msg)
            return True

        if self.map_material_chosen() is not None and (bids or mids):
            return self.retexture_selected_from_map(bids=bids, mids=mids, surface=surface)
        if hasattr(self, "paste_model_texture"):
            return self.paste_model_texture(mids if mids else None)
        self.statusBar().showMessage("No texture copied yet · Alt+Click a map or face, or press Ctrl+Shift+C")
        return False

    def retexture_selected_from_map(self, bids=None, mids=None, *, surface: str = "roof") -> bool:
        """1-click shortcut: find GeoTIFF/ground photo or map plate in the scene and project onto selected buildings/models."""
        prj = self.project
        if bids is None and mids is None:
            bids, raw_mids = self._selection_with_groups()
            mids = [mid for mid in raw_mids if not mtc.is_ground_map_model(prj.model(mid))]
            if not bids and not mids:
                bids = [b.id for b in prj.buildings]
                mids = [m.id for m in prj.models if not mtc.is_ground_map_model(m)]
        else:
            bids = list(bids or ())
            mids = [int(mid) for mid in (mids or ()) if not mtc.is_ground_map_model(prj.model(int(mid)))]

        if not bids and not mids:
            msg = "Draw or select a building or 3D model first to retexture from the map"
            self.statusBar().showMessage(msg)
            return False

        # 1. Offline-first: use any GeoTIFF / ground photo / map plate already in the scene
        grounds = mtc.find_ground_map_models(prj)
        if grounds:
            res = mtc.retexture_selection_from_map(prj, bids=bids, mids=mids, surface=surface, checkpoint=True)
            primary = mtc.sample_from_ground_model(grounds[0])
            if primary is not None:
                self._activate_copied_sample(primary, sync_bucket=True)
            if res["buildings"] == 0 and res["models"] == 0:
                self.statusBar().showMessage("Selected objects are locked: unlock them to retexture from the map")
                return False
            self._after_model_change()
            parts = []
            if res["buildings"]:
                nb = res["buildings"]
                parts.append(f"{nb} building{'s' if nb != 1 else ''}")
            if res["models"]:
                nm = res["models"]
                parts.append(f"{nm} 3D model{'s' if nm != 1 else ''}")
            msg = f"Retextured {' and '.join(parts)} from map '{res['source']}' (Ctrl+Z to undo)"
            self.statusBar().showMessage(msg)
            if hasattr(self, "cmd_bar"):
                self.cmd_bar.log(msg)
            return True

        # 2. Online fallback when no ground photo is in the scene yet
        if prj.location.is_set:
            xs0, ys0, xs1, ys1 = [], [], [], []
            for bid in bids:
                bb = mtc._building_roof_bounds(prj.building(bid))
                if bb is not None:
                    xs0.append(bb[0]); ys0.append(bb[1]); xs1.append(bb[2]); ys1.append(bb[3])
            for mid in mids:
                mb = mtc._model_xy_bounds(prj.model(mid))
                if mb is not None:
                    xs0.append(mb[0]); ys0.append(mb[1]); xs1.append(mb[2]); ys1.append(mb[3])
            if not xs0:
                return False
            pad = mapphoto.EDGE
            bounds = (min(xs0) - pad, min(ys0) - pad, max(xs1) + pad, max(ys1) + pad)
            source = self.map_paint_source()

            def _apply_online(photo):
                sample = mtc.sample_from_map_photo(photo)
                if sample is None:
                    return
                self._activate_copied_sample(sample, sync_bucket=True)
                self._map_material_thumb(photo)
                self._apply_projected_to_targets(sample, bids, mids)

            return self._with_map_photo(bounds, source, _apply_online, f"the {SOURCES[source]['name'].lower()} map",
                                        ("match", tuple(bids), tuple(mids)))

        self.error("No GeoTIFF / ground photo or map location found. Drop a GeoTIFF onto the 3D view, or set a "
                   "Location on Earth first.")
        return False

    def _sample_model_part(self, m, hit) -> str:
        """Sample Paint on a model: the clicked part's own material (a design's timber, glass ...), else the real
        picture under the click (a photo-textured model), else the part's colour."""
        k = hit.get("part")
        if k is not None and 0 <= k < len(m.parts):
            part = m.parts[k]
        else:
            part = next((p for p in m.parts if p.image is not None), m.parts[0] if m.parts else None)
        if part is None:
            return self._set_colour_material((200, 200, 200))
        if part.image is not None:
            made = dm.made_here(part.image)
            if made is not None:
                return self._set_material(made[0], part.image, made[1])
            name = self._copy_surface(hit, m.name)
            if name is not None:
                return name
            return self._set_material(m.name, np.asarray(part.image))
        return self._set_colour_material(part.color if part.color is not None else (200, 200, 200))

    def _copy_surface(self, hit, label: str):
        """Copy the real picture under the click off a textured surface (a 2 m piece, seen straight on)."""
        obj = hit.get("obj")
        if obj is None or obj.image is None or obj.uv is None or hit.get("cell") is None:
            return None
        got = dm.copy_texture(obj.vertices, obj.faces, obj.uv, obj.image, hit["cell"], hit["pos"], hit["normal"])
        if got is None:
            return None
        img, size = got
        return self._set_material(f"Copied from {label}", img, (size, size))

    def _sample_photo(self, hit):
        """Sample Paint on a photo stuck on a wall (Facade from photos): a detail photo (a real door, window,
        sign) whole, else a 2 m piece of the wall photo round the click. None if there is no photo there."""
        if not self.project.stickers:
            return None
        found = dm.sticker_at(self.project, hit["pos"], hit["normal"], hit.get("bid"))
        if found is None:
            return None
        st, a, b = found
        img, tile, whole = dm.sticker_picture(st, a, b)
        label = st.name or "the photo"
        return self._set_material(f"Photo of {label}" if whole else f"Copied from {label}", img, tile, fit=whole)

    def _paint_fits(self) -> bool:
        """Is the Paint Bucket's material a whole photo that fits each part of a model (not a tiled texture)?"""
        custom = getattr(self, "_custom_texture", None)
        fit = getattr(self, "_fit_image", None)
        return (custom is not None and fit is not None and custom[1] is fit
                and self.t_source.currentIndex() == self.t_source.count() - 1)

    def _set_material(self, name: str, image=None, tile=None, fit: bool = False) -> str:
        """Make *name* the Paint Bucket's material: a preset or map material by name, else the picture *image*
        (*fit*: a whole photo, stretched over each part of a model it paints)."""
        self._fit_image = None
        self._tile_as_shown()
        if image is None and self.t_source.findText(name) >= 0:
            self.t_source.setCurrentIndex(self.t_source.findText(name))
        else:
            self._custom_texture = (name, np.asarray(image))
            self._fit_image = self._custom_texture[1] if fit else None
            self.t_source.blockSignals(True)  # "Custom image…" without asking for a file
            self.t_source.setCurrentIndex(self.t_source.count() - 1)
            self.t_source.blockSignals(False)
        if tile is not None:
            self._set_tile(tile)
            if image is None or fit:  # a preset, a whole photo: the size as the boxes show it
                self._tile_as_shown()
        note = getattr(self, "mat_note", None)
        if note is not None:
            note.setText(f"Painting with {name}: click a wall, roof or 3D model (Alt+click takes a face's material).")
        return name

    def _set_colour_material(self, rgb) -> str:
        rgb = tuple(int(v) for v in list(rgb)[:3])
        return self._set_material("Colour #%02x%02x%02x" % rgb, np.full((8, 8, 3), rgb, np.uint8))

    # ------------------------------------------------------------------ the Materials panel
    def _map_material_items(self, mat_list):
        """The two map materials in the Materials panel's list."""
        from ..gui import thumb_icon

        for key, name in mapphoto.NAMES.items():
            it = QtWidgets.QListWidgetItem(thumb_icon(mapphoto.thumbnail(key), 56), name)
            it.setData(Qt.UserRole, name)
            it.setToolTip(f"The {SOURCES[key]['name'].lower()} map of the place: click a wall, a roof or a 3D model "
                          "to put the map picture of its place on it")
            mat_list.addItem(it)

    def _map_material_thumb_image(self, material_name: str, image: np.ndarray) -> None:
        mat_list = getattr(self, "mat_list", None)
        if mat_list is None or image is None:
            return
        from ..gui import thumb_icon

        h, w = image.shape[:2]
        s = min(h, w)
        if s < 1:
            return
        piece = image[(h - s) // 2:(h + s) // 2, (w - s) // 2:(w + s) // 2]
        for i in range(mat_list.count()):
            it = mat_list.item(i)
            if it.data(Qt.UserRole) == material_name:
                it.setIcon(thumb_icon(np.ascontiguousarray(piece), 56))

    def _map_material_thumb(self, photo):
        """Show a piece of the real photo on the material's tile once one has come."""
        self._map_material_thumb_image(photo.name, photo.image)

    def _sync_copied_texture_ui(self) -> None:
        """Update the Materials panel's copied-texture thumbnail, label, and Eyedropper button state."""
        sample = getattr(self, "_copied_texture", None)
        thumb = getattr(self, "copied_tex_thumb", None)
        label = getattr(self, "copied_tex_label", None)
        if thumb is not None and label is not None:
            if sample is not None:
                try:
                    thumb.setPixmap(_rgb_swatch_pixmap(sample.preview_image(56), 32))
                    thumb.setVisible(True)
                except Exception:
                    thumb.setVisible(False)
                if sample.is_projected:
                    label.setText(f"Copied map: {sample.label} (Projected)")
                    label.setToolTip(
                        f"Projected map texture from '{sample.label}' · click any wall, roof or 3D model, "
                        "or click Paste to Selected (Ctrl+Shift+V)"
                    )
                else:
                    label.setText(f"Copied: {sample.label}")
                    label.setToolTip(f"Copied '{sample.label}' · click Paste to Selected (Ctrl+Shift+V)")
            else:
                thumb.clear()
                thumb.setVisible(False)
                label.setText("No texture copied yet · Alt+Click any map or face")
                label.setToolTip("Click 'Copy from Map / Face' (or Alt+Click with Paint Bucket) on any GeoTIFF, "
                                 "map plate, building face, or 3D model.")
        btn = getattr(self, "copy_tex_btn", None)
        if btn is not None:
            picking = bool(getattr(self, "_sample_pick_mode", False))
            if btn.isChecked() != picking:
                btn.blockSignals(True)
                btn.setChecked(picking)
                btn.blockSignals(False)
        fbox = getattr(self, "geotiff_follow_box", None)
        if fbox is not None:
            want_follow = self.geotiff_auto_follow()
            if fbox.isChecked() != want_follow:
                fbox.blockSignals(True)
                fbox.setChecked(want_follow)
                fbox.blockSignals(False)

    def _map_paint_card(self, lay):
        """The Materials panel's SketchUp Copy/Paste Map Texture controls and 'Roofs from the map' card."""
        # ---- Copy / Paste Map Texture card (SketchUp-style 1-click workflow)
        cg = QtWidgets.QGroupBox("Copy / Paste Map Texture")
        cv = QtWidgets.QVBoxLayout(cg)
        cv.setSpacing(6)

        preview_row = QtWidgets.QHBoxLayout()
        preview_row.setSpacing(6)
        self.copied_tex_thumb = QtWidgets.QLabel()
        self.copied_tex_thumb.setObjectName("CopiedTexThumb")
        self.copied_tex_thumb.setFixedSize(32, 32)
        self.copied_tex_thumb.setScaledContents(True)
        self.copied_tex_thumb.setStyleSheet("border: 1px solid rgba(255,255,255,0.22); border-radius: 4px;")
        self.copied_tex_thumb.setVisible(False)
        self.copied_tex_label = QtWidgets.QLabel("No texture copied yet · Alt+Click any map or face")
        self.copied_tex_label.setObjectName("CopiedTexLabel")
        self.copied_tex_label.setWordWrap(True)
        self.copied_tex_label.setProperty("muted", True)
        preview_row.addWidget(self.copied_tex_thumb)
        preview_row.addWidget(self.copied_tex_label, 1)
        cv.addLayout(preview_row)

        btn_row = QtWidgets.QHBoxLayout()
        btn_row.setSpacing(4)
        self.copy_tex_btn = QtWidgets.QPushButton("Copy from Map / Face")
        self.copy_tex_btn.setObjectName("CopyTexBtn")
        self.copy_tex_btn.setCheckable(True)
        self.copy_tex_btn.setToolTip(
            "Copy texture from the selected map/GeoTIFF, building, or 3D model — or turn on 1-click Eyedropper "
            "mode to click any map or face in the 3D view (Ctrl+Shift+C / Alt+Click)."
        )
        self.copy_tex_btn.clicked.connect(lambda _=False: self.copy_texture_from_selection(allow_pick=True))
        btn_row.addWidget(self.copy_tex_btn)

        self.paste_tex_btn = QtWidgets.QPushButton("Paste to Selected")
        self.paste_tex_btn.setObjectName("PasteTexBtn")
        self.paste_tex_btn.setToolTip(
            "Paste the copied projected map or material onto the roofs of all selected buildings and onto the selected "
            "3D models in one undo step. For walls: point at a wall and press Ctrl+Shift+V, or click it with Paint."
        )
        self.paste_tex_btn.clicked.connect(lambda: self.paste_texture_to_selection())
        btn_row.addWidget(self.paste_tex_btn)
        cv.addLayout(btn_row)

        self.map_retex_btn = QtWidgets.QPushButton("Match GeoTIFF / Map")
        self.map_retex_btn.setObjectName("MapRetexBtn")
        self.map_retex_btn.setToolTip(
            "1-click shortcut: automatically finds the GeoTIFF / ground photo or map plate in the scene and projects "
            "it directly onto the selected building(s) and 3D model(s) with live GeoTIFF following (MAPTEX)."
        )
        self.map_retex_btn.clicked.connect(lambda: self.retexture_selected_from_map())
        cv.addWidget(self.map_retex_btn)

        self.geotiff_follow_box = QtWidgets.QCheckBox("Auto-follow GeoTIFF texture")
        self.geotiff_follow_box.setObjectName("GeoTiffFollowChk")
        self.geotiff_follow_box.setToolTip(
            "Automatically re-sample projected GeoTIFF / map roof textures whenever buildings are moved, "
            "rotated, scaled, resized, roofed, or when the GeoTIFF is edited in TIFF Studio."
        )
        self.geotiff_follow_box.setChecked(self.geotiff_auto_follow())
        self.geotiff_follow_box.toggled.connect(self.set_geotiff_auto_follow)
        cv.addWidget(self.geotiff_follow_box)

        lay.addWidget(cg)
        self._sync_copied_texture_ui()

        # ---- Roofs from the map card (online tile fetch + ground plate)
        g = QtWidgets.QGroupBox("Roofs from the map")
        v = QtWidgets.QVBoxLayout(g)
        row = QtWidgets.QHBoxLayout()
        self.map_paint_choice = QtWidgets.QComboBox()
        for key, name in mapphoto.NAMES.items():
            self.map_paint_choice.addItem(name, key)
        self.map_paint_choice.setCurrentIndex(max(0, self.map_paint_choice.findData(self.map_paint_source())))
        self.map_paint_choice.currentIndexChanged.connect(
            lambda _i: self.set_map_paint_source(self.map_paint_choice.currentData()))
        row.addWidget(self.map_paint_choice, 1)
        go = QtWidgets.QPushButton("Paint roofs")
        go.setToolTip("Every roof (the selected buildings, else all) takes the map's picture of what is under it. "
                      "One undo step. Same as Tools → Roofs from the map, or the MAPROOFS command.")
        go.clicked.connect(lambda: self.paint_roofs_from_map())
        row.addWidget(go)
        v.addLayout(row)
        self.map_paint_ground_box = QtWidgets.QCheckBox("Lay the map on the ground too")
        self.map_paint_ground_box.setToolTip("A flat picture of the map under the site, on its own layer (Map "
                                             "photo). Alt+click it with the Paint Bucket to take the photo.")
        self.map_paint_ground_box.setChecked(self.map_paint_ground())
        self.map_paint_ground_box.toggled.connect(self.set_map_paint_ground)
        v.addWidget(self.map_paint_ground_box)
        lay.addWidget(g)
