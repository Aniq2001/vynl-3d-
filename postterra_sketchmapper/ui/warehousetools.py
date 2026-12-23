"""The 3D Warehouse in the main window (warehouse.py is the data, ui/warehouse_window.py the window):

* ☰ › 3D Warehouse, the panel tray's 3D Warehouse panel (search with pictures, a click
  places) and the Components panel's Get models… button.
* Placing a model file (the "warehouse" mode): a box follows the mouse on the ground or a floor; a click places a
  copy of the model's component (ONE undo step), Ctrl+click places more, Esc stops. A model from My warehouse is a
  component preset and goes the community preset's way (ui/communitytools.py); a design goes the Designs way.
* Save to My warehouse… (the selection, kept as a component preset), Bring in a file…, and SketchUp's 3D
  Warehouse: a search opened in the user's browser (or inside the window) while the Downloads folder is watched,
  so a model downloaded there comes in by itself, onto the cursor.

Speed (12-09, "when i open it laggy"): nothing slow runs on the window's thread. Pictures are read, decoded, scaled
to the tile and (for designs) drawn on two background threads, the newest search first; model files are read there
too, and the 3D file reader (trimesh, 5-12 s to load the first time) is loaded there as soon as the warehouse
opens. The window only puts finished pictures on tiles."""
from __future__ import annotations

import itertools
import threading
import time
from pathlib import Path

import numpy as np
import shiboken6
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from .. import overlap
from .. import preset_use as pu
from .. import presets as pr
from .. import warehouse as wh
from . import store

WATCH_MINUTES = 30  # after "Search in my browser", the Downloads folder is watched this long
WATCH_KEY = "warehouse/watch_downloads"  # settings: watch while the window is open (the window's tick box)
THUMB_TRIANGLES = 6000  # the biggest triangles drawn on a model file's tile picture
KEPT_MODELS = 4  # model files kept read in memory (placing one again needs no reading)
TILE = 104  # px: the tile pictures (the tray's smaller tiles use them too)
BIG = 240  # px: the picture in the window's details
THREADS = 2  # background threads for pictures and model files
WARM_AFTER_MS = 2000  # the 3D file reader is loaded this long after the warehouse opens (not during its opening)
SHOW_EVERY_MS = 60  # finished pictures are put on the tiles together, at most this often (one repaint, not sixty)
SAVE_FIRST = (1 << 30) + 1  # thread-pool priorities: a model being saved, then a model file the user is waiting for,
LOAD_FIRST = 1 << 30  # then the warm-up, then pictures
WARM = 1 << 29
FILE_FILTER = "3D models (*.skp *.dae *.kmz *.glb *.zip *.obj *.stl *.ply *.3mf *.off *.fbx *.3ds *.usdz *.usda *.ifc)"


def _image(data) -> QtGui.QImage | None:
    """A picture from PNG / JPG / WebP bytes (Pillow reads what Qt can't). Safe on any thread."""
    if not data:
        return None
    img = QtGui.QImage.fromData(bytes(data))
    if not img.isNull():
        return img
    try:
        import io

        from PIL import Image

        with Image.open(io.BytesIO(bytes(data))) as im:
            rgba = np.ascontiguousarray(np.asarray(im.convert("RGBA")))
        h, w = rgba.shape[:2]
        return QtGui.QImage(rgba.data, w, h, w * 4, QtGui.QImage.Format_RGBA8888).copy()
    except Exception:  # noqa: BLE001 - not a picture
        return None


def _fit(img, side: int, dpr: float) -> QtGui.QImage | None:
    """*img* made no bigger than a *side* px square on a screen of *dpr* (scaled once, not at every paint)."""
    if img is None or img.isNull():
        return None
    px = max(1, int(round(side * dpr)))
    if img.width() > px or img.height() > px:
        img = img.scaled(px, px, Qt.KeepAspectRatio, Qt.SmoothTransformation)
    img.setDevicePixelRatio(dpr)
    return img


def _png_bytes(img: QtGui.QImage) -> bytes:
    buf = QtCore.QBuffer()
    buf.open(QtCore.QIODevice.WriteOnly)
    img.save(buf, "PNG")
    return bytes(buf.data())


def _warm_imports():
    """Load the 3D file reader ahead (its first load takes seconds), on a background thread."""
    import trimesh  # noqa: F401

    from .. import loaders  # noqa: F401


class _Bridge(QtCore.QObject):
    """Brings a background job's result back to the window's thread."""

    done = QtCore.Signal(int, object, object)  # job number, result, error


class _Job(QtCore.QRunnable):
    def __init__(self, bridge, number, fn):
        super().__init__()
        self.bridge, self.number, self.fn = bridge, number, fn
        self.setAutoDelete(True)

    def run(self):
        try:
            result, error = self.fn(), None
        except BaseException as e:  # noqa: BLE001 - handed back to the window's thread
            result, error = None, e
        try:
            self.bridge.done.emit(self.number, result, error)
        except RuntimeError:  # the window is gone
            pass


class _Once:
    """Background work that must not be lost: run by its thread or, if that never came to it, at the close; never
    by both."""

    def __init__(self, fn):
        self.fn, self.lock, self.ran = fn, threading.Lock(), False

    def __call__(self):
        with self.lock:
            if self.ran:
                return None
            self.ran = True
        return self.fn()


def _rgb(colour, image):
    if image is not None:
        a = np.asarray(image)
        if a.ndim == 3 and a.size:
            return a[..., :3].reshape(-1, 3).mean(axis=0)
    if colour is None:
        return np.array([170.0, 170.0, 170.0])
    c = np.asarray(colour, float)[:3]
    return c * 255.0 if c.max() <= 1.0 else c


def parts_pixmap(parts, side: int, dpr: float = 2.0) -> QtGui.QPixmap:
    """A drawing of a model's parts for its tile (the biggest triangles, each part in its mean colour)."""
    img = parts_image(parts, side, dpr)
    pm = QtGui.QPixmap.fromImage(img)
    pm.setDevicePixelRatio(dpr)
    return pm


def parts_image(parts, side: int, dpr: float = 2.0) -> QtGui.QImage:
    """parts_pixmap's drawing as a QImage (safe on any thread; an empty picture when there is nothing to draw)."""
    from .designs_panel import mesh_image

    tris, cols = [], []
    for p in parts:
        F = np.asarray(p.faces, int)
        if not len(F):
            continue
        tris.append(np.asarray(p.vertices, float)[F])
        cols.append(np.tile(_rgb(p.color, p.image), (len(F), 1)))
    if not tris:
        return QtGui.QImage()
    tris, cols = np.concatenate(tris), np.concatenate(cols)
    if len(tris) > THUMB_TRIANGLES:
        area = np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1)
        keep = np.argsort(-area)[:THUMB_TRIANGLES]
        tris, cols = tris[keep], cols[keep]
    return mesh_image(tris, cols, side, dpr)


class WarehouseTools:
    """Mixed into MainWindow."""

    # ------------------------------------------------------------------ set-up
    @property
    def warehouse(self) -> wh.Warehouse:
        """The warehouse (made the first time; its fetcher belongs to this window)."""
        w = getattr(self, "_warehouse", None)
        if w is None:
            from .. import community as cm
            from .mappicker import NetworkFetcher, polite_get

            raw_stream = store.settings().value(cm.STREAM_ONLY_KEY, True)
            stream_only = raw_stream if isinstance(raw_stream, bool) else str(raw_stream).strip().lower() not in ("0", "false", "no", "off")
            folder = store.app_data_dir() / "warehouse"
            fetcher = NetworkFetcher(self, cache_dir=folder / "web_cache", cache_mb=0 if stream_only else 64)
            w = self._warehouse = wh.Warehouse(folder, fetcher, api_get=lambda u, d: polite_get(fetcher, u, d),
                                               library=store.app_data_dir() / "models", stream_only=stream_only)
        return w

    def _init_warehouse(self):
        from .warehouse_window import SKETCHUP_PAGE

        self._wh_state()
        self.warehouse_act = QtGui.QAction("3D Warehouse… (ready-made models)", self,
                                           toolTip="Search ready-made models with pictures and put one in the design: "
                                                   "free models, My warehouse, SketchUp's 3D Warehouse downloads, "
                                                   "designs")
        self.warehouse_act.setProperty("tablerIcon", "building-warehouse")
        self.warehouse_act.triggered.connect(lambda: self.open_warehouse())
        self.save_warehouse_act = QtGui.QAction("Save to My warehouse… (the selection)", self,
                                                toolTip="Keep the selection in My warehouse, to place it in any design")
        self.save_warehouse_act.triggered.connect(lambda: self.save_to_my_warehouse())
        self.sketchup_warehouse_act = QtGui.QAction("SketchUp 3D Warehouse…", self,
                                                    toolTip="Search SketchUp's 3D Warehouse and bring a download in")
        self.sketchup_warehouse_act.triggered.connect(lambda: self.open_warehouse(place=SKETCHUP_PAGE))
        # the ☰ menu's own 3D Warehouse section, above what is there already (Add a sample model)
        menus = {a.text().replace("&", ""): a.menu() for a in self.main_menu.actions() if a.menu() is not None}
        menu = menus.get("3D Warehouse")
        if menu is not None:
            first = menu.actions()[0] if menu.actions() else None
            for act in (self.warehouse_act, self.sketchup_warehouse_act, self.save_warehouse_act):
                if first is not None:
                    menu.insertAction(first, act)
                else:
                    menu.addAction(act)

    def _wh_state(self):
        if hasattr(self, "_wh_pics"):
            return
        self._wh_pics: dict = {}  # (item key, big) -> QPixmap
        self._wh_models: dict = {}  # item key -> (parts, size), the last few read
        self._wh_place = None  # (item, parts, size) while placing
        self._wh_window = None
        self._wh_list_note = ""
        self._wh_seen: set = set()
        self._wh_sizes: dict = {}
        self._wh_since = 0.0
        self._wh_until = None
        self._wh_timer = None
        self._wh_downloads = getattr(self, "_wh_downloads", None)  # the Downloads folder watched (None: the user's)
        self._wh_waiting: dict = {}  # (item key, big) -> callbacks waiting for a picture being made
        self._wh_page = 0  # pictures of a newer page of tiles are made first
        self._wh_pool = None  # background threads (made when first needed)
        self._wh_bridge = None
        self._wh_stopped = False  # after _wh_stop_work (quitting): no new background work
        self._wh_jobs: dict = {}  # job number -> done(result, error)
        self._wh_numbers = itertools.count(1)
        self._wh_wanted: list = []  # [(item, tool then)] waiting to go on the cursor; the newest read well wins
        self._wh_warmed = False
        self._wh_shown: list = []  # (done, picture) to give out at the next showing
        self._wh_saves: list = []  # models being saved in My warehouse (_Once): finished even when the app closes
        self._wh_show_timer = None

    # ------------------------------------------------------------------ background work
    def _wh_run(self, fn, done, priority: int = 0):
        """fn() on a background thread; done(result, error) back on the window's thread."""
        self._wh_state()
        if self._wh_stopped:  # a timer or a picture callback after the stop: the window is going away
            return None
        if self._wh_pool is None:
            # The threads belong to the application, not to this window. PySide holds Python's lock while it deletes
            # a window; a pool deleted with it waits for its running job, and that job needs the lock: deleting the
            # window then waited for ever (it froze full test runs, 12-09).
            app = QtCore.QCoreApplication.instance()
            self._wh_pool = QtCore.QThreadPool(app)
            self._wh_pool.setMaxThreadCount(THREADS)
            self._wh_bridge = _Bridge(self._wh_pool)  # outlives the window: a job finishing late never emits on a gone object
            self._wh_bridge.done.connect(self._wh_job_done)
            self.destroyed.connect(self._wh_pool.clear)  # pictures still queued for a closed window aren't made
            if app is not None:  # quitting doesn't wait for pictures still to be drawn
                app.aboutToQuit.connect(self._wh_stop_work)
        number = next(self._wh_numbers)
        self._wh_jobs[number] = done
        self._wh_pool.start(_Job(self._wh_bridge, number, fn), priority)
        return number

    def _wh_stop_work(self):
        """Drop the background work not started yet and wait for the rest (closing: nothing is left running).
        Final: no new work starts afterwards."""
        if hasattr(self, "_wh_pics"):
            self._wh_stopped = True
        pool = getattr(self, "_wh_pool", None)
        if pool is not None:
            pool.clear()
            pool.waitForDone(10000)
        for save in getattr(self, "_wh_saves", []):  # still waiting its turn when the pool was cleared
            try:
                save()
            except Exception:  # noqa: BLE001 - closing: there is no window left to say it in
                pass
        if hasattr(self, "_wh_jobs"):
            self._wh_jobs.clear()
            self._wh_waiting.clear()

    def _wh_job_done(self, number, result, error):
        if not shiboken6.isValid(self):  # the window was deleted while the job ran
            return
        done = self._wh_jobs.pop(number, None)
        if done is not None:
            done(result, error)

    def _wh_warm(self, later: bool = False):
        """Load the 3D file reader ahead, once, so the first model placed doesn't wait seconds for it. *later*: in a
        moment (loading it takes the window's thread's turns too, so not while the warehouse is opening)."""
        self._wh_state()
        if self._wh_warmed:
            return
        if later:
            QtCore.QTimer.singleShot(WARM_AFTER_MS, self, lambda: self._wh_warm())
            return
        self._wh_warmed = True
        self._wh_run(_warm_imports, lambda *_: None, WARM)

    def _wh_dpr(self) -> float:
        try:
            return max(1.0, float(self.devicePixelRatioF()))
        except (AttributeError, RuntimeError):
            return 2.0

    # ------------------------------------------------------------------ the window and the panel
    def open_warehouse(self, query: str | None = None, place=None):
        """Show the 3D Warehouse window (one, kept); *place*: a source to show, or "sketchup"."""
        from .warehouse_window import SKETCHUP_PAGE, WarehouseWindow

        self._wh_state()
        w = self._wh_window
        made = w is None
        if made:
            w = self._wh_window = WarehouseWindow(self, self, query=query or "")
            w.set_watch_text(self._wh_folder(), self._wh_watch_setting())
            w.finished.connect(lambda *_: self._wh_closed())
        if place is not None:
            w.open_place(place)
        if query is not None:
            if not made:  # (a new window searched for it already)
                w.browser.search(query)
            w.su_search.setText(query)
        w.show()
        w.raise_()
        w.activateWindow()
        self._wh_warm(later=True)
        self.refresh_warehouse()
        if self._wh_watch_setting():
            self.watch_downloads(True)
        if place == SKETCHUP_PAGE:
            w.su_search.setFocus()
        else:
            w.browser.search_edit.setFocus()
        return w

    def _wh_closed(self):
        if self._wh_until is None:  # not after a search in the browser: stop watching with the window
            self.watch_downloads(False)

    def _wh_browsers(self) -> list:
        out = []
        tray = getattr(self, "wh_tray", None)
        if tray is not None:
            out.append(tray)
        if self._wh_window is not None:
            out.append(self._wh_window.browser)
        return out

    def _wh_say(self, text: str):
        self.statusBar().showMessage(text)
        for b in self._wh_browsers():
            b.note(text)

    def refresh_warehouse(self, force: bool = False):
        """Poly Haven's list (fetched when over a day old, or *force*) and the folders looked at again."""
        self._wh_state()
        if force:
            self._wh_pics = {k: v for k, v in self._wh_pics.items() if not k[0].startswith(("file:", "folder:"))}
            self.warehouse.forget()
        self.warehouse.refresh_polyhaven(self._wh_listed, force=force)

    def _wh_listed(self, items, status):
        before = self._wh_list_note
        if status in ("ok", "cached"):
            self._wh_list_note = ""
        elif status == "offline":
            self._wh_list_note = ("No internet: Poly Haven's free models can't be listed now. Models you downloaded "
                                  "before still place.")
        else:
            self._wh_list_note = "Poly Haven did not answer: its free models can't be listed now. Try Refresh later."
        if status == "cached" and before == self._wh_list_note:
            return  # the list the tiles already show: no search again
        self._wh_refresh_browsers()

    def _wh_refresh_browsers(self):
        """Search again in every browser (a hidden one when it is next shown)."""
        for b in self._wh_browsers():
            b.refresh()

    def _warehouse_tray(self, lay):
        """The panel tray's 3D Warehouse panel."""
        from .warehouse_window import SKETCHUP_PAGE, WarehouseBrowser

        self._wh_state()
        self.wh_tray = WarehouseBrowser(self, compact=True)
        self.wh_tray.chosen.connect(lambda it: self.use_warehouse_item(it))
        lay.addWidget(self.wh_tray)
        grid = QtWidgets.QGridLayout()
        buttons = (("Open 3D Warehouse…", lambda: self.open_warehouse(self.wh_tray.search_edit.text() or None),
                    "The 3D Warehouse window: bigger pictures, details, every place models come from"),
                   ("SketchUp 3D Warehouse…", lambda: self.open_warehouse(place=SKETCHUP_PAGE),
                    "Trimble's 3D Warehouse in your browser: what you download comes in by itself"),
                   ("Save to My warehouse…", lambda: self.save_to_my_warehouse(),
                    "Keep the selection in My warehouse, to place it in any design"),
                   ("Bring in a file…", lambda: self.bring_in_warehouse_file_dialog(),
                    "Add a model file (.skp, .dae, .kmz, .glb, .zip …) and place it"),
                   ("Import…", lambda: self.import_model_dialog(), "Bring in a 3D model file as it is (not a component)"),
                   ("Open folder", lambda: self._open_library_folder(),
                    "Your Model library folder: model files put there show here"))
        for i, (text, fn, tip) in enumerate(buttons):
            b = QtWidgets.QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(fn)
            grid.addWidget(b, i // 2, i % 2)
        lay.addLayout(grid)
        credit = QtWidgets.QLabel(f'<a href="{wh.PH_SITE}">{wh.PH_CREDIT}</a>')
        credit.setOpenExternalLinks(True)
        credit.setProperty("muted", True)
        lay.addWidget(credit)

    def _warehouse_tray_fill(self):
        self._wh_warm(later=True)
        self.refresh_warehouse()
        self.wh_tray.refresh()

    # ------------------------------------------------------------------ pictures
    def _wh_new_page(self):
        """A browser starts a new page of tiles: its pictures are made before older ones still waiting."""
        self._wh_state()
        self._wh_page += 1

    def _wh_picture(self, item, done, big: bool = False):
        """done(QPixmap) with the item's picture, now when it is ready, else once it is made on a background thread
        (read from disk, fetched, or for a design drawn); nothing when it has none."""
        self._wh_state()
        key = (item.key, big)
        if key in self._wh_pics:
            done(self._wh_pics[key])
            return
        waiting = self._wh_waiting.get(key)
        if waiting is not None:  # already being made
            waiting.append(done)
            return
        self._wh_waiting[key] = [done]
        side, dpr = (BIG if big else TILE), self._wh_dpr()
        priority = 2 * self._wh_page + (1 if big else 0)
        store_ = self.warehouse

        def made(img, _error=None):
            self._wh_picture_made(key, img)

        if item.source == "designs":
            from .designs_panel import design_image

            ident = item.ident
            self._wh_run(lambda: _fit(design_image(ident, side, 2.0), side, dpr), made, priority)
            return
        if item.source == "mine":
            self._wh_run(lambda: _fit(_image(store_.mine_thumb(item)), side, dpr), made, priority)
            return
        kept = store_.kept_thumb(item)
        if kept is not None:
            self._wh_run(lambda: _fit(_image(kept.read_bytes()), side, dpr), made, priority)
            return

        def fetched(data):
            if data:
                self._wh_run(lambda: _fit(_image(data), side, dpr), made, priority)
            else:
                made(None)

        store_.thumb(item, fetched)

    def _wh_picture_made(self, key, img):
        pm = None
        if isinstance(img, QtGui.QImage) and not img.isNull():
            pm = QtGui.QPixmap.fromImage(img)
            pm.setDevicePixelRatio(img.devicePixelRatio())
            self._wh_pics[key] = pm
        waiting = self._wh_waiting.pop(key, [])
        if pm is None or not waiting:
            return
        self._wh_shown += [(done, pm) for done in waiting]
        if self._wh_show_timer is None:
            self._wh_show_timer = QtCore.QTimer(self, singleShot=True, interval=SHOW_EVERY_MS,
                                                timeout=self._wh_show_pictures)
        if not self._wh_show_timer.isActive():
            self._wh_show_timer.start()

    def _wh_show_pictures(self):
        """Put the pictures made since the last time on their tiles, with one repaint of each list."""
        ready, self._wh_shown = self._wh_shown, []
        lists = [b.list for b in self._wh_browsers()]
        for lst in lists:
            lst.setUpdatesEnabled(False)
        try:
            for done, pm in ready:
                done(pm)
        finally:
            for lst in lists:
                lst.setUpdatesEnabled(True)

    # ------------------------------------------------------------------ using an item
    def use_warehouse_item(self, item) -> bool:
        """Put *item* on the cursor: a design or a saved model straight away, a model file once it is here (a Poly
        Haven model downloads once)."""
        self._wh_state()
        if getattr(self, "is_presenting", False):
            return False
        self._wh_wanted = []  # a model file still being read is not put on the cursor any more
        if item.source == "designs":
            ok = bool(self.start_design(item.ident))
            if ok:
                self._wh_hide_window()
            return ok
        if item.source == "mine":
            try:
                preset, _warnings = pr.read_preset(Path(item.path).read_bytes(), pu.catalogue())
            except OSError as e:
                self.error(f"{item.name} could not be read: {e}")
                return False
            except pr.PresetError as e:
                self.error(f"{item.name} can't be used: {e}.")
                return False
            ok = bool(self.start_preset_placing(preset))
            if ok:
                self._wh_hide_window()
            return ok
        if item.key in self._wh_models:
            parts, size = self._wh_models[item.key]
            return self.start_warehouse_placing(item, parts, size)
        self._wh_wait_for(item)
        self._wh_warm()
        if self.warehouse.downloaded(item) is None and item.source == "polyhaven":
            self._wh_say(f"Downloading {item.name} from Poly Haven…")
            self.warehouse.fetch(item, lambda path, status: self._wh_fetched(item, path, status))
            return True
        path = self.warehouse.downloaded(item)
        if path is None:
            self.error(f"{item.name} is no longer on this PC.")
            return False
        return self._wh_load(item, path)

    def _wh_fetched(self, item, path, status):
        if path is None:
            if status == "offline":
                text = f"{item.name} could not be downloaded: no internet. Try again when you are online."
            else:
                text = f"{item.name} could not be downloaded: {status.split(':', 1)[-1].strip()}."
            self._wh_drop_wanted(item)
            self._wh_say(text)
            self._hint(text)
            return
        self._wh_load(item, path)

    def _wh_load(self, item, path, quiet: bool = False, after=None) -> bool:
        """Read model file *path* on a background thread (the window stays free), then put it on the cursor if it is
        still the one picked last. after(ok) is told how the reading went. True: the reading started."""
        self._wh_state()
        self._wh_say(f"Opening {item.name}…")
        QtWidgets.QApplication.setOverrideCursor(Qt.BusyCursor)
        want_picture = item.source in ("files", "folder") and not self.warehouse.has_thumb(item)

        def work():
            parts, size = wh.model_parts(path)
            png = None
            if want_picture:
                img = parts_image(parts, 128)
                png = _png_bytes(img) if not img.isNull() else None
            return parts, size, png

        self._wh_run(work, lambda result, error: self._wh_loaded(item, path, result, error, quiet, after), LOAD_FIRST)
        return True

    def _wh_loaded(self, item, path, result, error, quiet, after):
        QtWidgets.QApplication.restoreOverrideCursor()
        if error is not None:
            if isinstance(error, ValueError):
                text = str(error)
            elif type(error).__name__ == "SketchUpUnavailable":
                text = (f"{Path(path).name} is from SketchUp 2020 or older: download it again as SketchUp 2021 or "
                        "newer, Collada (.dae) or Google Earth (.kmz), or set up the SketchUp SDK (☰ File › SketchUp "
                        "files…).")
            else:
                text = f"{Path(path).name} can't be read: {error}"
            self._wh_say(text)
            if not quiet:
                self.error(text)
            if after is not None:
                after(False)
            self._wh_drop_wanted(item)
            return
        parts, size, png = result
        self._wh_models[item.key] = (parts, size)
        while len(self._wh_models) > KEPT_MODELS:
            self._wh_models.pop(next(iter(self._wh_models)))
        if getattr(self.warehouse, "stream_only", False) and item.source == "polyhaven":
            self.warehouse.remove(item)
        if png and not getattr(self.warehouse, "stream_only", False):
            self.warehouse.keep_thumb(item, png)
            self._wh_pics.pop((item.key, False), None)
            self._wh_pics.pop((item.key, True), None)
            self._wh_refresh_browsers()
        if after is not None:
            after(True)
        if not any(it.key == item.key for it, _mode in self._wh_wanted):
            self._wh_say(f"{item.name} is ready: pick it again to place it")
        self._wh_place_wanted()

    def _wh_wait_for(self, item):
        """*item* goes on the cursor once it is read, unless something newer that reads well comes first, another
        model is picked, or another tool is taken meanwhile."""
        self._wh_wanted = [(it, m) for it, m in self._wh_wanted if it.key != item.key]
        self._wh_wanted.append((item, getattr(self, "click_mode", None)))

    def _wh_drop_wanted(self, item):
        """*item* could not be read: the one waiting before it may go on the cursor instead."""
        self._wh_wanted = [(it, m) for it, m in self._wh_wanted if it.key != item.key]
        self._wh_place_wanted()

    def _wh_place_wanted(self):
        """Put the newest model waiting on the cursor once it has been read."""
        if not self._wh_wanted:
            return
        item, mode = self._wh_wanted[-1]
        if item.key not in self._wh_models:
            return  # still being read (or downloaded)
        self._wh_wanted = []
        if mode != getattr(self, "click_mode", None):  # another tool was taken meanwhile: kept read, not placed
            self._wh_say(f"{item.name} is ready: pick it again to place it")
            return
        parts, size = self._wh_models[item.key]
        self.start_warehouse_placing(item, parts, size)

    def _wh_hide_window(self):
        if self._wh_window is not None and self._wh_window.isVisible():
            self._wh_window.hide()

    # ------------------------------------------------------------------ the "warehouse" mode
    def start_warehouse_placing(self, item, parts, size) -> bool:
        if getattr(self, "is_presenting", False):
            return False
        self.set_mode("warehouse")
        self._wh_place = (item, parts, size)
        self._wh_hide_window()
        self._hint(f"Click the ground, a floor or a roof to place {item.name} · Ctrl+click places more · Esc cancels")
        self.statusBar().showMessage(f"{item.name} · {item.credit}" + (f" · {wh.PH_CREDIT}"
                                                                         if item.source == "polyhaven" else ""))
        return True

    def _warehouse_where(self, x, y):
        p = self._design_ground_point(x, y)
        return None if p is None else np.asarray(p, float)

    def _warehouse_mouse_move(self, x, y):
        if getattr(self, "click_mode", None) != "warehouse" or getattr(self, "_wh_place", None) is None:
            return
        item, _parts, size = self._wh_place
        p = self._warehouse_where(x, y)
        if p is None:
            for name in ("preview", "preview_label"):
                self.plotter.remove_actor(name, render=False)
            self.plotter.render()
            return
        w, d, h = (list(size) + [1.0, 1.0, 1.0])[:3]
        ring = np.array([(-w / 2, -d / 2), (w / 2, -d / 2), (w / 2, d / 2), (-w / 2, d / 2), (-w / 2, -d / 2)])
        ring = ring + p[:2]
        z0, z1 = p[2] + 0.03, p[2] + max(h, 0.1)
        lines = [np.column_stack([ring, np.full(5, z0)]), np.column_stack([ring, np.full(5, z1)])]
        lines += [np.array([[*ring[k], z0], [*ring[k], z1]]) for k in range(4)]
        self._show_preview(lines, [[*ring[2], z1]], [item.name])

    def _warehouse_click(self, x, y, ctrl=False) -> bool:
        if getattr(self, "click_mode", None) != "warehouse" or getattr(self, "_wh_place", None) is None:
            return False
        p = self._warehouse_where(x, y)
        item = self._wh_place[0]
        if p is None:
            self._hint(f"Click the ground, a floor or a roof for {item.name}")
            return False
        return self.place_warehouse(p, keep=ctrl)

    def place_warehouse(self, point, normal=(0.0, 0.0, 1.0), keep: bool = False) -> bool:
        """Place a copy of the model being placed at *point* (one undo step); *keep*: stay for another."""
        if self._wh_place is None:
            return False
        item, parts, _size = self._wh_place
        before_b = {b.id for b in self.project.buildings}
        before_m = {m.id for m in self.project.models}
        try:
            g = wh.place(self.project, item, parts, point, normal, parent=getattr(self, "edit_context", None))
        except ValueError as e:
            self._hint(str(e))
            return False
        new_b = [x.id for x in self.project.buildings if x.id not in before_b]
        new_m = [x.id for x in self.project.models if x.id not in before_m]
        hidden = self._overlap_hidden() if hasattr(self, "_overlap_hidden") else None
        ok, dz, ref = overlap.check_new_items(self.project, new_b, new_m, allow_stack=True, hidden=hidden)
        if not ok:
            if self.project.undo():
                self.project._redo.pop()
            self._overlap_notify_blocked(ref)
            return False
        if not keep:
            self.set_mode("select")
            self._wh_place = None
        self._after_model_change()
        self.select_group(g.id)
        prefix = f"{overlap.stacked_msg(ref)} · " if abs(dz) > 1e-6 and ref is not None else ""
        self._hint(f"{prefix}{item.name} placed (a copy of the component '{g.definition}') · Ctrl+Z takes it back"
                   + (" · click to place another" if keep else ""))
        return True

    # ------------------------------------------------------------------ My warehouse
    def save_to_my_warehouse(self, name: str | None = None) -> bool:
        """Keep the selection in My warehouse (a component preset, as a shared one; its picture drawn here). The
        selection is read now; packing it runs on a background thread, and the status bar says how it goes.
        True: the saving started."""
        self._wh_state()
        bids, mids = self._selection()
        if not bids and not mids:
            self.error("Select what to keep first: a building, a group, a component or a model.")
            return False
        prj = self.project
        kind = pu.share_kind(prj, bids, mids)
        default, category = self._share_names(kind, bids, mids)
        if name is None:
            name, ok = QtWidgets.QInputDialog.getText(self, "Save to My warehouse", "Name in My warehouse:",
                                                      text=default)
            if not ok:
                return False
        name = str(name).strip()[:pr.MAX_NAME] or default
        info = {"name": name, "category": category, "description": "", "tags": [],
                "author": self._community_author()}
        try:
            pack = pu.prepare_preset(prj, bids, mids, info)
            draw = self._share_picture(kind, bids, mids)
        except (pr.PresetError, ValueError) as e:
            self._wh_saved(name, None, e)
            return False
        store_ = self.warehouse
        save = _Once(lambda: store_.save_mine(name, pack(draw())))
        self._wh_saves.append(save)
        self.statusBar().showMessage(f"Saving {name} in My warehouse… you can keep working")

        def done(path, error):
            self._wh_saves.remove(save)
            self._wh_saved(name, path, error)

        if getattr(self, "synchronous", False):  # a script or the self-test reads the result right after
            try:
                done(save(), None)
            except Exception as e:  # noqa: BLE001 - said in the window, as below
                done(None, e)
            return True
        self._wh_run(save, done, SAVE_FIRST)
        return True

    def _wh_saved(self, name: str, path, error):
        if error is not None:
            self.statusBar().showMessage(f"{name} was not saved")
            self.error(f"{name} can't be kept in My warehouse: {error}")
            return
        self._wh_pics.pop((f"mine:{path.name}", False), None)
        self._wh_refresh_browsers()
        self.statusBar().showMessage(f"Saved {name} in My warehouse: place it in any design from the 3D Warehouse")

    def remove_warehouse_item(self, item) -> bool:
        self._wh_state()
        if not self.warehouse.remove(item):
            return False
        self._wh_models.pop(item.key, None)
        for big in (False, True):
            self._wh_pics.pop((item.key, big), None)
        self._wh_refresh_browsers()
        self.statusBar().showMessage(f"Removed {item.name} from this PC")
        return True

    # ------------------------------------------------------------------ files: by hand, and from SketchUp's 3D Warehouse
    def bring_in_warehouse_file(self, path, origin: str = "a file", quiet: bool = False) -> bool:
        """Keep model file *path* in the warehouse (Downloaded) and put it on the cursor once it is read (on a
        background thread). False when it is refused at once (not a model file, too big)."""
        self._wh_state()
        try:
            item = self.warehouse.add_file(path, origin)
        except ValueError as e:
            self._wh_say(str(e))
            if not quiet:
                self.error(str(e))
            return False
        name = Path(path).name

        def after(ok):
            if not ok:  # not a model this app reads: not kept either
                self.warehouse.remove(item)
            for b in self._wh_browsers():
                b.search()
                if ok:
                    b.select_key(item.key)
            if ok and origin == wh.SKETCHUP:
                self.statusBar().showMessage(f"Brought in {name} from SketchUp's 3D Warehouse: click where it goes")

        self._wh_warm()
        self._wh_wait_for(item)
        return self._wh_load(item, Path(item.path), quiet=quiet, after=after)

    def bring_in_warehouse_file_dialog(self):
        start = str(self._wh_folder())
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Bring a model into the 3D Warehouse", start, FILE_FILTER)
        if path:
            self.bring_in_warehouse_file(path)

    def open_sketchup_warehouse(self, query: str = "") -> str:
        """Open a 3D Warehouse search in the user's browser and watch the Downloads folder for a while."""
        from .warehouse_web import search_url

        url = search_url(query)
        QtGui.QDesktopServices.openUrl(QtCore.QUrl(url))
        self.watch_downloads(True, minutes=WATCH_MINUTES)
        text = (f"Opened 3D Warehouse in your browser. For {WATCH_MINUTES} minutes, a model you download into "
                f"{self._wh_folder()} comes in here by itself.")
        if self._wh_window is not None:
            self._wh_window.su_status.setText(text)
        self.statusBar().showMessage(text)
        return url

    def _wh_folder(self) -> Path:
        return Path(self._wh_downloads) if self._wh_downloads else wh.downloads_folder()

    def _wh_watch_setting(self) -> bool:
        return str(store.settings().value(WATCH_KEY, "true")).lower() in ("true", "1")

    def watch_downloads(self, on: bool = True, minutes: float | None = None):
        """Watch the Downloads folder (every 2 s) for new model files; *minutes*: keep on that long even with the
        window closed."""
        self._wh_state()
        if self._wh_timer is None:
            self._wh_timer = QtCore.QTimer(self, interval=2000, timeout=self._check_downloads)
        if on:
            if not self._wh_timer.isActive():
                self._wh_since = time.time() - 2.0
                self._wh_sizes = {}
                self._wh_timer.start()
            if minutes is not None:
                self._wh_until = time.time() + minutes * 60.0
        else:
            self._wh_timer.stop()
            self._wh_until = None
        if self._wh_window is not None:
            self._wh_window.set_watch_text(self._wh_folder(), self._wh_timer.isActive())

    def _wh_watch_box(self, on: bool):
        """The window's tick box: remembered, and watching starts or stops."""
        store.settings().setValue(WATCH_KEY, "true" if on else "false")
        self.watch_downloads(on)

    def _check_downloads(self) -> list:
        """Bring in finished model downloads (a file is taken once its size held still for one look)."""
        took = []
        for p in wh.new_downloads(self._wh_folder(), self._wh_since, self._wh_seen):
            try:
                size = p.stat().st_size
            except OSError:
                continue
            if self._wh_sizes.get(str(p)) != size:
                self._wh_sizes[str(p)] = size
                continue
            self._wh_seen.add(str(p))
            took.append(p)
            self.bring_in_warehouse_file(p, wh.SKETCHUP, quiet=True)
        window_open = self._wh_window is not None and self._wh_window.isVisible()
        if not window_open and (self._wh_until is None or time.time() > self._wh_until):
            self.watch_downloads(False)
        return took
