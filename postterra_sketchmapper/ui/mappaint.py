"""Paint with the map: the Paint Bucket's map materials, its Sample Paint (Alt+click) and Roofs from the map.

* **Satellite photo** and **Street map** are materials (Materials panel, Surface material list). With one of them
  the Paint Bucket gives the clicked building's roof the piece of the map that lies under it, seen from straight
  above, like a projected texture in SketchUp. A group takes it on every roof.
* **Alt+click** with the Paint Bucket takes the material of what is clicked (SketchUp's Sample Paint): a wall's
  brick, a roof's picture, a model's colour. On the map's ground plate it takes the map photo itself, so the next
  roofs clicked get the photo under them (SketchUp's way: sample the Add Location snapshot, paint the roofs).
  On a real textured surface (a scan, a GLB / GDB / OBJ model with photo textures) it copies the real picture under
  the click, a 1 m piece seen straight on; on a photo on a wall (Facade from photos) a detail photo whole (a real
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

import numpy as np
from PySide6 import QtWidgets
from PySide6.QtCore import Qt

from .. import design_materials as dm
from .. import mapphoto
from ..geo import GeoFrame, LocationError
from . import store
from .mappicker import SOURCES, NetworkFetcher

MAP_MATERIALS = {name: key for key, name in mapphoto.NAMES.items()}  # "Satellite photo": "satellite", ...
NEED_PLACE = ("Put the design on the map first (File → Find location on the map, or File → Export for maps → "
              "Location on Earth): then the roofs can take the map's photo of the place.")


def _flag(value, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return bool(value)


class MapPaintTools:
    def _init_map_paint(self):
        self._map_photos = {}  # (source, place) -> the MapPhoto fetched last, for more roofs without the web
        self._map_job_n = 0  # the newest fetch; an older one's tiles are dropped when they come
        self._own_map_fetcher = None
        self.map_paint_busy = False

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

    def fetch_map_photo(self, bounds, source: str, done, what: str = "the map photo"):
        """Fetch the tiles over the drawing's box *bounds* and call ``done(photo)`` with the MapPhoto. When the
        map has too little there, the user is told and *done* is not called. Raises LocationError / ValueError
        when the design has no usable place."""
        frame = GeoFrame(self.project.location, self.project.offset)
        info = SOURCES[source]
        job = mapphoto.plan_photo(frame, bounds, source, info["max_zoom"])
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
                self.statusBar().showMessage(msg)
                self.error(msg)
                return
            self._map_photos = {k: v for k, v in self._map_photos.items() if k[0] != source}
            self._map_photos[(source, place)] = photo
            done(photo)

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

    # ------------------------------------------------------------------ Roofs from the map
    def paint_roofs_from_map(self, ids=None, source: str | None = None, ground: bool | None = None, done=None,
                             note: str = "") -> bool:
        """Give roofs the map's picture of their place: the buildings *ids* (None: the selected ones, else all),
        from *source* ('satellite' or 'streets'; None: the Materials panel's choice), with *ground* the map is
        laid on the ground under them too. One undo step. True when it started (the tiles may still be coming)."""
        prj = self.project
        if not prj.location.is_set:
            self.error(NEED_PLACE)
            return False
        if prj.building_mesh is None or not prj.buildings:
            self.error("Roofs from the map paints the roofs of buildings: draw one, or Find outlines and Build 3D "
                       "blocks in a scan.")
            return False
        source = source if source in SOURCES else self.map_paint_source()
        ground = self.map_paint_ground() if ground is None else bool(ground)
        if ids is None:
            ids = self._selected_building_ids() or [b.id for b in prj.buildings]
        editable = getattr(self, "_editable", lambda _bid: True)
        wanted = {int(i) for i in ids}
        blds = [b for b in prj.buildings if b.id in wanted and editable(b.id)]
        if not blds:
            self.error("Those buildings are on a locked layer: unlock it to paint their roofs.")
            return False
        margin = mapphoto.GROUND_MARGIN if ground else mapphoto.EDGE
        bounds = mapphoto.site_bounds([b.polygon for b in blds], margin)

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
            if done is not None:
                done(res)

        photo = self._photo_at_hand(source, bounds)
        if photo is not None:
            paint(photo)
            return True
        try:
            self.fetch_map_photo(bounds, source, paint,
                                 what=f"the {SOURCES[source]['name'].lower()} map for {len(blds)} roof"
                                      + ("s" if len(blds) != 1 else ""))
        except (LocationError, ValueError) as e:
            self.error(str(e))
            return False
        return True

    def _cmd_maproofs(self):
        self.paint_roofs_from_map()

    def map_on_ground(self) -> bool:
        """True while a map plate is shown (the view then leaves out its ground grid, which would show through)."""
        prj = self.project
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

    def _paint_map_click(self, hit) -> bool:
        source = self.map_material_chosen()
        if hit is None:
            self._hint("Click a building's roof: it takes the map's photo of what is under it")
            return False
        if hit.get("mid") is not None:
            m = self.project.model(hit["mid"])
            if m is not None and str(m.source).startswith(mapphoto.SOURCE_PREFIX):
                self._hint("This is the map itself · click a building's roof to give it the photo under it")
            else:
                self._hint("The map photo goes on buildings' roofs · models keep their own look")
            return False
        bid = hit.get("bid")
        if bid is None:
            self._hint("Click a building's roof: it takes the map's photo of what is under it")
            return False
        ids = [bid]
        if self.project.groups:  # a closed group takes it on every roof, as other materials
            hb, _hm = self._hit_items(bid, None)
            ids = sorted(hb) or ids
        note = "" if hit["normal"][2] > 0.5 else " (a photo from above shows roofs, so the roof took it)"
        self.set_map_paint_source(source)
        return self.paint_roofs_from_map(ids, source, ground=False, note=note)

    def sample_at(self, x, y) -> bool:
        """SketchUp's Sample Paint (Alt+click with the Paint Bucket) at display coordinates (x, y)."""
        return self.sample_material(self._model_hit(x, y))

    def sample_material(self, hit) -> bool:
        """Take the material of the face *hit* (a _model_hit result) as the current one, staying in Paint."""
        from ..project import KIND_NAMES
        from ..texturing import PRESETS

        prj = self.project
        if hit is None:
            self._hint("Alt+click a wall, roof or model to take its material")
            return False
        name = None
        if hit.get("mid") is not None:
            m = prj.model(hit["mid"])
            if m is None:
                return False
            if str(m.source).startswith(mapphoto.SOURCE_PREFIX):
                name = self._set_material(mapphoto.NAMES.get(m.source[len(mapphoto.SOURCE_PREFIX):], "Satellite photo"))
            elif m.color is not None:
                name = self._set_colour_material(m.color)
            else:
                name = self._sample_model_part(m, hit)
        elif hit.get("bid") is not None:
            nz = hit["normal"][2]
            kind = "roof" if nz > 0.5 else ("floor" if nz < -0.5 else "walls")
            tex = prj.building_textures.get(int(hit["bid"]), {}).get(kind) or prj.textures.get(kind)
            name = self._sample_photo(hit)  # a photo stuck on the wall is what shows there: take that
            if name is not None:
                pass
            elif tex is None:
                code = {v: k for k, v in KIND_NAMES.items()}[kind]
                name = self._set_colour_material(prj.colors.get(code, (200, 200, 200)))
            elif mapphoto.material_source(tex.name):
                name = self._set_material(mapphoto.NAMES[mapphoto.material_source(tex.name)])
            elif tex.name in PRESETS:
                name = self._set_material(tex.name, tile=(tex.tile_w, tex.tile_h))
            else:
                name = self._set_material(tex.name or "Sampled", np.asarray(tex.image), (tex.tile_w, tex.tile_h))
        elif hit.get("obj") is not None:  # the opened scan's own textured surface
            name = self._copy_surface(hit, "the scan")
        if name is None:
            self._hint("Alt+click a wall, roof or model to take its material")
            return False
        fits = " · it fits each part of a model you click" if self._paint_fits() else ""
        self.statusBar().showMessage(f"Took {name} · click faces to paint with it{fits} (Alt+click takes another)")
        return True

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
        """Copy the real picture under the click off a textured surface (a 1 m piece, seen straight on)."""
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
        sign) whole, else a 1 m piece of the wall photo round the click. None if there is no photo there."""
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
        if image is None and self.t_source.findText(name) >= 0:
            self.t_source.setCurrentIndex(self.t_source.findText(name))
        else:
            self._custom_texture = (name, np.asarray(image))
            self._fit_image = self._custom_texture[1] if fit else None
            self.t_source.blockSignals(True)  # "Custom image…" without asking for a file
            self.t_source.setCurrentIndex(self.t_source.count() - 1)
            self.t_source.blockSignals(False)
        if tile is not None:
            self.t_w.setValue(float(tile[0]))
            self.t_h.setValue(float(tile[1]))
        note = getattr(self, "mat_note", None)
        if note is not None:
            note.setText(f"Painting with {name}: click a wall or roof (Alt+click takes a face's material).")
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
            it.setToolTip(f"The {SOURCES[key]['name'].lower()} map of the place: click a roof to give it the "
                          "picture of what is under it (the design must be on the map)")
            mat_list.addItem(it)

    def _map_material_thumb(self, photo):
        """Show a piece of the real photo on the material's tile once one has come."""
        mat_list = getattr(self, "mat_list", None)
        if mat_list is None:
            return
        from ..gui import thumb_icon

        h, w = photo.image.shape[:2]
        s = min(h, w)
        piece = photo.image[(h - s) // 2:(h + s) // 2, (w - s) // 2:(w + s) // 2]
        for i in range(mat_list.count()):
            it = mat_list.item(i)
            if it.data(Qt.UserRole) == photo.name:
                it.setIcon(thumb_icon(np.ascontiguousarray(piece), 56))

    def _map_paint_card(self, lay):
        """The Materials panel's 'From the map' part: the automation's button and its choices."""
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
