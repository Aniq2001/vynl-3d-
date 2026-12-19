"""The map under the design, for the main window: a satellite picture of the place, or your own aerial photo.

* A design that has a Location gets a satellite picture of its place lying flat under it by itself, like SketchUp's
  Add Location: after any change to the design (and after the Location window is OK'd) the window waits a second,
  then fetches the map in the background if the design has grown outside the mapped area or the Location changed.
  Nothing is asked and nothing blocks editing. Where the design is, and which way it is turned, is chosen in the
  Location window (its map picker).
* Show > Map under the design switches it (on by default, kept). The 5 m grid hides while the map shows, and the
  imagery's credit shows in the 3D view's lower right. Once Roofs from the map has laid the map photo on the
  ground as a model (ui/mappaint.py), that plate is the map and this one steps aside.
* File > Put an aerial photo under the design… lays your own photo on the ground: exactly, with a world file, or
  under the middle of the design to be moved, turned and scaled into place like any model.

A mixin like MapTools: it uses the window's project, plotter, statusBar, cmd_bar, error and synchronous.
"""
from __future__ import annotations

import threading
import traceback
import urllib.request
from pathlib import Path

import numpy as np
import pyvista as pv
from PySide6 import QtCore, QtGui, QtWidgets

from .. import _vtk as vtk
from .. import mapheights, osm
from ..photo_ground import MAX_SIDE, PHOTO_FILTER, load_photo, photo_place, side_for_many, world_corners
from . import graphics, store
from .photo_grips import is_photo_ground

MAP_NAME = "osm_map"
MAP_DELAY_MS = 1000
# the map lies just under ground level: above the ground plane (0.02 m under), under your own photo
# (0.005 m over) and under the buildings' floors
MAP_LIFT = -0.008
LOADING = "Getting the map"
BIG_MAP = 1000.0  # metres across: from this size on, the status bar says the map is coming until it is in
NO_MAP = "Couldn't reach the satellite map, and no map of this place is saved yet."
NO_HEIGHTS = "Couldn't get the heights of this place: the map stays flat."
OLD_TILES = "Couldn't reach the satellite map: showing the map pieces saved earlier."
SHOW_AROUND = "Show the satellite map around it"
MAP_ROW = "Satellite map"  # its row in the Scene list
PHOTO_IS_MAP = ("Your photo is the map here, so the satellite map is hidden. To see it around the photo, right-click "
                f"the photo > {SHOW_AROUND}.")


class _MapSignals(QtCore.QObject):
    done = QtCore.Signal(object)
    failed = QtCore.Signal(str)


class _MapJob(QtCore.QRunnable):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn
        self.signals = _MapSignals()

    def run(self):
        try:
            result = self.fn()
        except Exception as e:  # reported in the status bar: the map is never worth an error box
            self.signals.failed.emit(f"{e}\n\n{traceback.format_exc()}")
            return
        self.signals.done.emit(result)


class MapLayer:
    # ------------------------------------------------------------------ setup
    def _init_map_layer(self):
        if not hasattr(self, "map_wanted"):
            self.map_wanted = store.map_on()
        self._map_opener = urllib.request.urlopen  # the self-test puts a fake here: it never reaches the network
        self._map_key = None  # what the drawn map was made for: (Location, offset, ground height)
        self._map_area = None  # the area it covers (local xmin, ymin, xmax, ymax)
        self._map_hills = False  # the drawn map has the place's real heights (Toggle Terrain)
        self._map_drawn = None  # (mesh, texture): put back when the view was cleared
        self._map_job = None
        self._map_again = False
        self._told_photo_map = False  # the status bar said once how to bring the map back round your photo
        self._map_timer = QtCore.QTimer(self, singleShot=True, interval=MAP_DELAY_MS, timeout=self._map_check)
        app = QtCore.QCoreApplication.instance()
        if app is not None:  # Qt waits for background work before the app is gone: a big map stops at its next tile
            app.aboutToQuit.connect(self._stop_map_on_its_way)
        credit = self.map_credit = vtk.vtkTextActor()
        credit.SetInput("")
        tp = credit.GetTextProperty()
        tp.SetFontSize(10)
        tp.SetJustificationToRight()
        tp.SetVerticalJustificationToBottom()
        tp.SetBackgroundOpacity(0.75)
        tp.SetFrame(False)
        credit.GetPositionCoordinate().SetCoordinateSystemToDisplay()
        credit.SetVisibility(False)
        credit.SetPickable(False)
        self.plotter.renderer.AddViewProp(credit)
        self.plotter.renderer.AddObserver("StartEvent", self._place_credit)
        self._colour_credit()

    def _map_actions(self) -> list:
        """Show > Map under the design and Show > Put an aerial photo under the design… (made once)."""
        if not hasattr(self, "map_act"):
            if not hasattr(self, "map_wanted"):
                self.map_wanted = store.map_on()
            self.map_act = QtGui.QAction("Map under the design", self, checkable=True, checked=self.map_wanted,
                                         toolTip="A satellite picture of the place under a design that has a "
                                                 "Location (Export → Location on Earth…)")
            self.map_act.toggled.connect(lambda on: self.set_map_wanted(on))
            self.photo_act = QtGui.QAction("Put an aerial photo or GeoTIFF map under the design…", self,
                                           toolTip="Your own aerial or drone photos, or GeoTIFF maps (.tif), on the "
                                                   "ground: placed exactly by their GeoTIFF tags or world file (.jgw, "
                                                   ".pgw, .tfw, .wld), else under the design to line up. Ctrl+A "
                                                   "picks every tile of a map at once")
            self.photo_act.triggered.connect(lambda *_: self.add_photo_ground_dialog())
            self.terrain_act = QtGui.QAction("Toggle Terrain (real hills)", self, checkable=True,
                                             checked=self.project.map_terrain,
                                             toolTip="SketchUp's Toggle Terrain: the map under the design flat, or "
                                                     "with the place's real hills and valleys")
            self.terrain_act.toggled.connect(lambda on: self.set_map_terrain(on))
        return [self.map_act, self.terrain_act, self.photo_act]

    def _colour_credit(self):
        vs = self.view_style
        tp = self.map_credit.GetTextProperty()
        tp.SetColor(*QtGui.QColor(vs.label_text).getRgbF()[:3])
        tp.SetBackgroundColor(*QtGui.QColor(vs.label_bg).getRgbF()[:3])

    def _place_credit(self, *_):
        """In the lower right corner of the free part of the view, under the orientation axes (which keep clear of
        the side panels), as a web map puts its credit line (window pixels)."""
        ren = self.plotter.renderer
        width = ren.GetRenderWindow().GetSize()[0]
        dpr = self.plotter.interactor.devicePixelRatioF()
        widget = getattr(ren, "axes_widget", None)
        right = widget.GetViewport()[2] if widget is not None else 1.0
        self.map_credit.GetTextProperty().SetFontSize(round(10 * dpr))
        self.map_credit.SetPosition(right * width - 8 * dpr, 5 * dpr)

    # ------------------------------------------------------------------ switching
    def set_map_wanted(self, on: bool, save: bool = True):
        """Show > Map under the design. *save* keeps the choice (an automatic switch-off when offline doesn't)."""
        on = bool(on)
        self.map_wanted = on
        if save:
            store.set_map_on(on)
        if hasattr(self, "map_act") and self.map_act.isChecked() != on:
            self.map_act.blockSignals(True)
            self.map_act.setChecked(on)
            self.map_act.blockSignals(False)
        self._sync_map_tree_item()
        if not on:
            self._map_timer.stop()
            self._stop_map_on_its_way()
            self._remove_map()
            return
        if not self.project.location.is_set:
            if not self.synchronous:
                self._ask_for_place()
            return
        self.map_follow(now=True)

    # ------------------------------------------------------------------ its row in the Scene list
    def _map_tree_shown(self) -> bool:
        """The map's row is in the Scene list once the design has a place on Earth (the map can show then)."""
        return bool(self.project.location.is_set)

    def _map_tree_ticked(self) -> bool:
        return bool(getattr(self, "map_wanted", False)) and not self._own_photo_map() and not self._map_plate_here()

    def _add_map_tree_item(self, tree) -> None:
        """'Satellite map' at the foot of the Scene list (the owner, 18 December): tick shows the map under the
        design, untick hides it, like Show > Map under the design."""
        if not self._map_tree_shown():
            return
        it = QtWidgets.QTreeWidgetItem([MAP_ROW, "Map under the design"])
        it.setData(0, QtCore.Qt.UserRole, ("map", None))
        it.setFlags(QtCore.Qt.ItemIsEnabled | QtCore.Qt.ItemIsUserCheckable)
        it.setCheckState(0, QtCore.Qt.Checked if self._map_tree_ticked() else QtCore.Qt.Unchecked)
        it.setToolTip(0, "The satellite map under the design · untick to hide it, tick to show it")
        tree.addTopLevelItem(it)

    def _map_tree_item(self):
        tree = getattr(self, "scene_tree", None)
        if tree is None:
            return None
        for i in range(tree.topLevelItemCount()):
            it = tree.topLevelItem(i)
            data = it.data(0, QtCore.Qt.UserRole)
            if data and tuple(data)[0] == "map":
                return it
        return None

    def _sync_map_tree_item(self) -> None:
        """The row's tick follows the map after Show > Map under the design or a photo taking its place."""
        it = self._map_tree_item()
        if it is None:
            return
        want = QtCore.Qt.Checked if self._map_tree_ticked() else QtCore.Qt.Unchecked
        if it.checkState(0) != want:
            tree = self.scene_tree
            was = tree.blockSignals(True)
            it.setCheckState(0, want)
            tree.blockSignals(was)

    def _map_tree_item_changed(self, item) -> None:
        on = item.checkState(0) == QtCore.Qt.Checked
        if on == self._map_tree_ticked():
            return
        if not on:
            self.set_map_wanted(False)
        else:
            if not self.map_wanted:
                self.set_map_wanted(True)
            if self._own_photo_map():  # a locked photo is the map: show the satellite map round it too
                self.set_map_round_photo(True)
        self.statusBar().showMessage("Satellite map shown" if on else "Satellite map hidden · tick it in the Scene "
                                     "list to bring it back", 5000)
        self._sync_map_tree_item()

    def set_map_round_photo(self, on: bool):
        """Right-click a photo locked in its place > Show the satellite map around it (kept with the design). Off:
        the photo is the map and the satellite map steps aside. On turns the map on if it was switched off."""
        on = bool(on)
        self.project.map_round_photo = on
        self._sync_map_tree_item()
        if on and not self.map_wanted:
            return self.set_map_wanted(True)
        self.map_follow(now=True)

    def _map_round_photo_action(self, menu, mids) -> None:
        """'Show the satellite map around it' (a tick) in the right-click menu of a photo locked in its place, when
        the design has a place on Earth (an unlocked photo has the map under it anyway, to line it up on)."""
        prj = self.project
        if not prj.location.is_set:
            return
        locked = prj.locked_items()[1]
        if not any(i in locked and is_photo_ground(prj.model(i)) for i in mids):
            return
        act = menu.addAction(SHOW_AROUND)
        act.setCheckable(True)
        act.setChecked(bool(prj.map_round_photo and self.map_wanted))
        act.setToolTip("Off: your photo is the map and the satellite map is hidden. On: the satellite map shows "
                       "around it too")
        act.toggled.connect(self.set_map_round_photo)

    def set_map_terrain(self, on: bool):
        """Toggle Terrain: the map with the place's real hills, or flat (kept with the design). Turns the map on."""
        on = bool(on)
        self.project.map_terrain = on
        self._terrain_tick()
        if on and not self.map_wanted:
            return self.set_map_wanted(True)
        if on and not self.project.location.is_set:
            if not self.synchronous:
                self._ask_for_place()
            return
        self.map_follow(now=True)

    def _terrain_tick(self):
        act = getattr(self, "terrain_act", None)
        if act is not None and act.isChecked() != self.project.map_terrain:
            act.blockSignals(True)
            act.setChecked(self.project.map_terrain)
            act.blockSignals(False)

    def _cmd_toggleterrain(self):
        self.set_map_terrain(not self.project.map_terrain)
        self.cmd_bar.log("Toggle Terrain: the map has the place's real hills" if self.project.map_terrain
                         else "Toggle Terrain: the map is flat")

    def _ground_under_map(self):
        """The flat ground plane steps aside while the map has hills: it would hide the valleys."""
        ground = self.plotter.actors.get("ground")
        if ground is not None:
            hills = self._map_drawn is not None and self._map_hills and self.plotter.actors.get(MAP_NAME) is not None
            ground.SetVisibility(not hills)

    def _ask_for_place(self):
        box = QtWidgets.QMessageBox(self)
        box.setWindowTitle("Map under the design")
        box.setText("Where on Earth is this design? The map shows once the design has a place.")
        location = box.addButton("Find it on the map…", QtWidgets.QMessageBox.AcceptRole)
        box.addButton(QtWidgets.QMessageBox.Cancel)
        box.exec()
        if box.clickedButton() is location:
            self.ask_location()

    def map_showing(self) -> bool:
        """True while the map is drawn (the grid hides then)."""
        actor = self.plotter.actors.get(MAP_NAME)
        return actor is not None and bool(actor.GetVisibility())

    # ------------------------------------------------------------------ following the design
    def map_follow(self, now: bool = False):
        """After a change: in a second, fetch the map if the design left the mapped area or its place changed."""
        self._terrain_tick()  # another design was opened, perhaps
        if not getattr(self, "map_wanted", False):
            return
        if not self.project.location.is_set:
            if self._map_drawn is not None:  # a new scene, or the Location was taken away
                self._map_timer.stop()
                self._remove_map()
            return
        if now:
            self._map_timer.stop()
            self._map_check()
        else:
            self._map_timer.start()

    def _design_xy(self) -> tuple:
        prj = self.project
        lo, hi = [], []
        sb = prj.scene_bounds()
        if sb is not None:
            lo.append(np.asarray(sb[0], float)[:2])
            hi.append(np.asarray(sb[1], float)[:2])
        data = getattr(prj, "data", None)
        if getattr(prj, "is_point_cloud", False) and hasattr(data, "xy_bounds") and len(data.points):
            x0, y0, x1, y1 = data.xy_bounds()  # kept by the cloud: this runs a second after every edit
            lo.append(np.array([x0, y0]))
            hi.append(np.array([x1, y1]))
            data = None
        try:
            pts = None if data is None else data.points if getattr(prj, "is_point_cloud", False) else (
                data.combined()[0] if getattr(prj, "is_mesh", False) else None)
        except Exception:
            pts = None
        if pts is not None and len(pts):
            lo.append(np.asarray(pts, float)[:, :2].min(axis=0))
            hi.append(np.asarray(pts, float)[:, :2].max(axis=0))
        if not lo:
            return 0.0, 0.0, 0.0, 0.0
        a, b = np.min(lo, axis=0), np.max(hi, axis=0)
        return float(a[0]), float(a[1]), float(b[0]), float(b[1])

    def _map_key_now(self) -> tuple:
        prj = self.project
        return (repr(prj.location.to_dict()), tuple(np.round(np.asarray(prj.offset, float), 3).tolist()),
                round(float(prj.ground_z()), 3), round(float(getattr(prj, "map_size", 0.0) or 0.0), 1),
                bool(prj.map_terrain))

    def _map_plate_here(self) -> bool:
        """True when Roofs from the map has laid the map photo on the ground as a model (ui/mappaint.py): that
        plate is the map then, so ours steps aside instead of lying under it as a second one."""
        from ..mapphoto import SOURCE_PREFIX

        return any(str(m.source).startswith(SOURCE_PREFIX) for m in self.project.models)

    def _grid_follows_photo(self):
        """The 5 m grid steps aside under a photo that is the map, as under the map (render_ground asks
        map_on_ground): after a photo was locked, unlocked or hidden. Drawn again only when that changed."""
        if not hasattr(self, "render_ground"):
            return
        before = getattr(self, "_ground_key", None)
        self.render_ground(render=False)
        if getattr(self, "_ground_key", None) != before:
            self.plotter.render()

    def _own_photo_map(self) -> bool:
        """True when a photo of the ground is locked in its place and showing (a TIF laid with Location Lock, or a
        photo you locked): it is the map then, so the satellite map steps aside, unless the design asks for it
        around the photo (set_map_round_photo). A photo still being lined up isn't locked: the map stays for that."""
        prj = self.project
        if getattr(prj, "map_round_photo", False):
            return False
        locked = prj.locked_items()[1]
        if not locked:
            return False
        hidden = set(prj.hidden_items()[1]) | set(getattr(self, "hidden_models", ()))
        return any(m.id in locked and m.id not in hidden and is_photo_ground(m) for m in prj.models)

    def _stop_map_on_its_way(self):
        """A map still being fetched stops at its next tile (it isn't wanted any more)."""
        stop = getattr(self, "_map_stop", None)
        if stop is not None and self._map_job is not None:
            stop.set()

    def map_area_shown(self):
        """The ground (local xmin, ymin, xmax, ymax) the map under the design covers now, or None: no map, or one that
        is about to be made again (another place or Map size, or the design outgrew it). The Location window draws
        its square there, so it shows where the map really is after modelling."""
        area = getattr(self, "_map_area", None)
        if not getattr(self, "map_wanted", False) or area is None or self._map_key != self._map_key_now():
            return None
        if osm.needs_refetch(area, self._design_xy()):
            return None
        return tuple(float(v) for v in area)

    def _map_check(self):
        if not self.map_wanted or not self.project.location.is_set:
            self._stop_map_on_its_way()  # e.g. the Location was removed
            return
        own = self._own_photo_map()
        self._grid_follows_photo()
        if own or self._map_plate_here():
            if own:
                self._stop_map_on_its_way()  # nobody sees a map under your photo: no tiles fetched for it
                if not self._told_photo_map:
                    self._told_photo_map = True
                    self.statusBar().showMessage(PHOTO_IS_MAP, 15000)
                    self.cmd_bar.log(PHOTO_IS_MAP)
            if self._map_drawn is not None or self.plotter.actors.get(MAP_NAME) is not None:
                self._remove_map()
            return
        if self._map_job is not None:  # a map is on its way: look again when it is here
            self._map_again = True
            if getattr(self, "_map_job_key", None) != self._map_key_now():
                self._stop_map_on_its_way()  # its size or place changed: it isn't wanted any more
            return
        design, key = self._design_xy(), self._map_key_now()
        if key == self._map_key and not osm.needs_refetch(self._map_area, design):
            self._put_map_back()
            return
        self._fetch_map(design, key)

    def _fetch_map(self, design, key):
        prj = self.project
        try:
            frame = prj.geo_frame()
        except Exception:  # no usable place: nothing to map
            return
        area = osm.map_area(design, getattr(prj, "map_size", 0.0))  # the Map size chosen in the Location window
        z = prj.ground_z() + MAP_LIFT
        cache = osm.TileCache(store.app_data_dir() / "satellite_tiles")
        hills, height_cache = bool(prj.map_terrain), osm.TileCache(store.app_data_dir() / "height_tiles")
        opener = self._map_opener
        stop = self._map_stop = threading.Event()
        self._map_job_key = key

        def work():
            try:
                m = osm.map_image(frame, area, cache, opener, cancelled=stop.is_set)
                whole = m.needed or (m.image.width // osm.TILE) * (m.image.height // osm.TILE)
                if m.missing >= whole:
                    return m, None, None, False
                heights = None
                if hills:
                    try:
                        heights = mapheights.height_map(frame, area, height_cache, opener, cancelled=stop.is_set)
                    except osm.MapOffline:
                        pass  # flat then, and _map_made says so
            except osm.MapCancelled:
                return None  # a newer map is wanted: done() looks again
            if heights is None:
                return m, osm.drape_mesh(frame, area, m, z), np.asarray(m.image), False
            mesh = osm.drape_mesh(frame, area, m, z, mapheights.grid_points(area), heights.above_origin)
            return m, mesh, np.asarray(m.image), True

        def loaded():
            if self.statusBar().currentMessage().startswith(LOADING):
                self.statusBar().clearMessage()

        def done(result):
            self._map_job = None
            loaded()
            if result is not None:  # None: stopped on its way, a newer one is wanted
                self._map_made(result, area, key)
            if self._map_again:
                self._map_again = False
                self._map_check()

        def failed(msg):
            self._map_job = None
            loaded()
            self.statusBar().showMessage(f"The map couldn't be made: {msg.splitlines()[0]}", 8000)
            if self._map_again:  # another place or size was asked for meanwhile: that one may well work
                self._map_again = False
                self._map_check()

        if self.synchronous:
            self._map_job = True
            done(work())
            return
        across = max(area[2] - area[0], area[3] - area[1])
        if across >= BIG_MAP:  # many tiles: say so until the map is in, not just for a moment
            self.statusBar().showMessage(f"{LOADING} ({across / 1000:.3g} km across; the first time takes a while)…")
        else:
            self.statusBar().showMessage(f"{LOADING}…", 3000)
        job = _MapJob(work)
        job.signals.done.connect(done)
        job.signals.failed.connect(failed)
        self._map_job = job
        QtCore.QThreadPool.globalInstance().start(job)

    def _map_made(self, result, area, key):
        if not self.map_wanted:
            return
        if key != self._map_key_now():  # the place changed while the map was on its way
            self._map_again = True
            return
        if self._map_plate_here() or self._own_photo_map():  # a map photo or your own came while ours was on its way
            return
        m, mesh, picture, hills = result
        if mesh is None:
            self._remove_map()
            self.set_map_wanted(False, save=False)
            self.statusBar().showMessage(NO_MAP, 10000)
            self.cmd_bar.log(NO_MAP)
            return
        tex = pv.Texture(graphics.fit_texture(picture))  # within what this PC's graphics hold
        tex.InterpolateOn()
        tex.MipmapOn()  # no shimmer when seen from far
        self._map_drawn = (mesh, tex)
        self._map_key, self._map_area, self._map_hills = key, area, hills
        if self.project.map_terrain and not hills:  # no heights to be had: flat, and the switch says so
            self.project.map_terrain = False
            self._map_key = self._map_key_now()
            self._terrain_tick()
            self.statusBar().showMessage(NO_HEIGHTS, 10000)
            self.cmd_bar.log(NO_HEIGHTS)
        self._draw_map()
        if m.offline and m.missing:
            self.statusBar().showMessage(OLD_TILES, 10000)
            self.cmd_bar.log(OLD_TILES)

    def _draw_map(self):
        mesh, tex = self._map_drawn
        actor = self.plotter.add_mesh(mesh, texture=tex, lighting=False, pickable=False, name=MAP_NAME,
                                      reset_camera=False)
        # Keep the background map slightly behind ground photos so GeoTIFFs never z-fight from afar
        mapper = getattr(actor, "mapper", None) or (actor.GetMapper() if hasattr(actor, "GetMapper") else None)
        if mapper is not None and hasattr(mapper, "SetRelativeCoincidentTopologyPolygonOffsetParameters"):
            mapper.SetRelativeCoincidentTopologyPolygonOffsetParameters(2.0, 8.0)
        grid = self.plotter.actors.get("grid")
        if grid is not None:
            grid.SetVisibility(False)
        self._ground_under_map()
        self.map_credit.SetInput("")
        self.map_credit.SetVisibility(False)
        self.plotter.render()

    def _put_map_back(self):
        if self._map_drawn is not None and self.plotter.actors.get(MAP_NAME) is None:
            self._draw_map()

    def _remove_map(self):
        had = self.plotter.actors.get(MAP_NAME) is not None
        self.plotter.remove_actor(MAP_NAME, render=False)
        self._map_drawn = self._map_key = self._map_area = None
        self._map_hills = False
        self._ground_under_map()
        self.map_credit.SetInput("")
        self.map_credit.SetVisibility(False)
        grid = self.plotter.actors.get("grid")
        if grid is not None:
            grid.SetVisibility(True)
        if had:
            self.plotter.render()

    # ------------------------------------------------------------------ your own photo
    def add_photo_ground_dialog(self, path=None, max_side=None, interactive=None):
        """Put aerial photos or GeoTIFF maps under the design: each exactly where its world file or its GeoTIFF tags
        say (turned into the design's coordinate system) and locked there, as the TIF Studio's Location Lock does, so
        the satellite map steps aside for it; else placed interactively on the ground (2-click or drag)
        when picked from a dialog, or placed under the design when called programmatically. Several can be picked at
        once (Ctrl+A: the tiles of one big map); then each is made smaller so all of them fit the graphics card. The
        file is read on a helper thread. Returns the new model when it is made straight away (the self-test)."""
        picked_via_dialog = path is None
        use_interactive = picked_via_dialog if interactive is None else bool(interactive)
        if path is None:
            paths = self._ask_open_paths("Put aerial photos or GeoTIFF maps under the design (Ctrl+A picks all)",
                                         PHOTO_FILTER)
            if len(paths) > 1:
                side = side_for_many(len(paths))
                self.open_many(paths, lambda p: self.add_photo_ground_dialog(p, max_side=side, interactive=False))
                return None
            if not paths:
                return None
            path = paths[0]
        path, side = str(path), int(max_side or MAX_SIDE)

        def work():
            try:
                place = photo_place(path)
                corners = None
                if place.wf is not None:
                    from PIL import Image

                    Image.MAX_IMAGE_PIXELS = None
                    with Image.open(path) as im:
                        corners = world_corners(place.wf, *im.size)  # the full picture's pixels, not the smaller one
                return place, corners, load_photo(path, side), None
            except Exception as e:  # reported on the main thread
                return None, None, None, e

        made = []

        def done(result):
            place, corners, image, err = result
            if err is not None:
                return self.error(f"Could not read the photo {Path(path).name}: {err}")
            if corners is None and use_interactive and hasattr(self, "begin_photo_place"):
                self.begin_photo_place(path, image)
                return
            try:
                m = self.project.add_photo_ground(path, corners, epsg=place.epsg, image=image)
            except ValueError as e:
                return self.error(str(e))
            if corners is not None:  # in its place already, nothing to line up: locked, it is the map (_own_photo_map)
                self.project.set_model_locked([m.id], True, checkpoint=False)  # laid and locked: one undo step
            made.append(m)
            self._after_model_change()
            if hasattr(self, "_set_selection"):
                self._set_selection(set(), {m.id})
            else:
                if hasattr(self, "bld_list"):
                    self.bld_list.clearSelection()
                self.selected_models = {m.id}
                self._model_selection_changed()
            if corners is not None:
                self.reset_view()  # where its file says: maybe far from what was in view
            how = (f"Placed by {place.how} and locked there (right-click > Unlock to move it)" if corners is not None
                   else "Drag a corner grip to resize, drag inside to move, or Lock its layer")
            self.statusBar().showMessage(f"{m.name}: {how} (Ctrl+Z to undo)")
            self.cmd_bar.log(f"Aerial photo '{m.name}' · {how}")

        self.run_task(f"Reading {Path(path).name}…", work, done)
        return made[0] if made else None
