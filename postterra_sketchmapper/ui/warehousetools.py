"""The 3D Warehouse in the main window (warehouse.py is the data, ui/warehouse_window.py the window):

* File › 3D Warehouse…, View › 3D Warehouse…, the panel tray's 3D Warehouse panel (search with pictures, a click
  places) and the Components panel's Get models… button.
* Placing a model file (the "warehouse" mode): a box follows the mouse on the ground or a floor; a click places a
  copy of the model's component (ONE undo step), Ctrl+click places more, Esc stops. A model from My warehouse is a
  component preset and goes the community preset's way (ui/communitytools.py); a design goes the Designs way.
* Save to My warehouse… (the selection, kept as a component preset), Bring in a file…, and SketchUp's 3D
  Warehouse: a search opened in the user's browser (or inside the window) while the Downloads folder is watched,
  so a model downloaded there comes in by itself, onto the cursor."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from .. import preset_use as pu
from .. import presets as pr
from .. import warehouse as wh
from . import store

WATCH_MINUTES = 30  # after "Search in my browser", the Downloads folder is watched this long
WATCH_KEY = "warehouse/watch_downloads"  # settings: watch while the window is open (the window's tick box)
THUMB_TRIANGLES = 30000
KEPT_MODELS = 4  # model files kept read in memory (placing one again needs no reading)
FILE_FILTER = "3D models (*.skp *.dae *.kmz *.glb *.zip *.obj *.stl *.ply *.3mf *.off)"


def _pixmap(data) -> QtGui.QPixmap | None:
    """A picture from PNG / JPG / WebP bytes (Pillow reads what Qt can't)."""
    if not data:
        return None
    pm = QtGui.QPixmap()
    if pm.loadFromData(bytes(data)):
        return pm
    try:
        import io

        from PIL import Image

        with Image.open(io.BytesIO(bytes(data))) as im:
            rgba = np.ascontiguousarray(np.asarray(im.convert("RGBA")))
        h, w = rgba.shape[:2]
        return QtGui.QPixmap.fromImage(QtGui.QImage(rgba.data, w, h, w * 4, QtGui.QImage.Format_RGBA8888).copy())
    except Exception:  # noqa: BLE001 - not a picture
        return None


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
    from .designs_panel import mesh_pixmap

    tris, cols = [], []
    for p in parts:
        F = np.asarray(p.faces, int)
        if not len(F):
            continue
        tris.append(np.asarray(p.vertices, float)[F])
        cols.append(np.tile(_rgb(p.color, p.image), (len(F), 1)))
    if not tris:
        return QtGui.QPixmap()
    tris, cols = np.concatenate(tris), np.concatenate(cols)
    if len(tris) > THUMB_TRIANGLES:
        area = np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1)
        keep = np.argsort(-area)[:THUMB_TRIANGLES]
        tris, cols = tris[keep], cols[keep]
    return mesh_pixmap(tris, cols, side, dpr)


class WarehouseTools:
    """Mixed into MainWindow."""

    # ------------------------------------------------------------------ set-up
    @property
    def warehouse(self) -> wh.Warehouse:
        """The warehouse (made the first time; its fetcher belongs to this window)."""
        w = getattr(self, "_warehouse", None)
        if w is None:
            from .mappicker import NetworkFetcher, polite_get

            folder = store.app_data_dir() / "warehouse"
            fetcher = NetworkFetcher(self, cache_dir=folder / "web_cache", cache_mb=64)
            w = self._warehouse = wh.Warehouse(folder, fetcher, api_get=lambda u, d: polite_get(fetcher, u, d),
                                               library=store.app_data_dir() / "models")
        return w

    def _init_warehouse(self):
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
        menus = {a.text().replace("&", ""): a.menu() for a in self.main_menu.actions() if a.menu() is not None}
        file_menu, view = menus.get("File"), menus.get("View")
        if file_menu is not None:
            acts = file_menu.actions()
            at = next((i for i, a in enumerate(acts) if a.text().startswith("Import 3D model")), None)
            before = acts[at + 1] if at is not None and at + 1 < len(acts) else None
            for act in (self.warehouse_act, self.save_warehouse_act):
                if before is not None:
                    file_menu.insertAction(before, act)
                else:
                    file_menu.addAction(act)
        if view is not None:
            view.addSeparator()
            view.addAction("3D Warehouse…", lambda: self.open_warehouse())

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
        self._wh_draw: list = []
        self._wh_draw_timer = None

    # ------------------------------------------------------------------ the window and the panel
    def open_warehouse(self, query: str | None = None, place=None):
        """Show the 3D Warehouse window (one, kept); *place*: a source to show, or "sketchup"."""
        from .warehouse_window import SKETCHUP_PAGE, WarehouseWindow

        self._wh_state()
        w = self._wh_window
        if w is None:
            w = self._wh_window = WarehouseWindow(self, self)
            w.set_watch_text(self._wh_folder(), self._wh_watch_setting())
            w.finished.connect(lambda *_: self._wh_closed())
        if place is not None:
            w.open_place(place)
        if query is not None:
            w.browser.search(query)
            w.su_search.setText(query)
        w.show()
        w.raise_()
        w.activateWindow()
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
        self.warehouse.refresh_polyhaven(self._wh_listed, force=force)

    def _wh_listed(self, items, status):
        if status in ("ok", "cached"):
            self._wh_list_note = ""
        elif status == "offline":
            self._wh_list_note = ("No internet: Poly Haven's free models can't be listed now. Models you downloaded "
                                  "before still place.")
        else:
            self._wh_list_note = "Poly Haven did not answer: its free models can't be listed now. Try Refresh later."
        for b in self._wh_browsers():
            b.search()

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
        self.refresh_warehouse()
        self.wh_tray.search()

    # ------------------------------------------------------------------ pictures
    def _wh_picture(self, item, done, big: bool = False):
        """done(QPixmap) with the item's picture, now or once it is fetched (nothing when it has none)."""
        self._wh_state()
        key = (item.key, big)
        if key in self._wh_pics:
            done(self._wh_pics[key])
            return

        def give(pm):
            if pm is not None and not pm.isNull():
                self._wh_pics[key] = pm
                done(pm)

        if item.source == "designs":  # drawn by the Designs panel's painter: a few at a time, after the list shows
            job = (item.ident, 240 if big else 104, give)
            if big:  # the detail picture is the one being looked at: draw it first
                self._wh_draw.insert(0, job)
            else:
                self._wh_draw.append(job)
            if self._wh_draw_timer is None:
                self._wh_draw_timer = QtCore.QTimer(self, singleShot=True, interval=0, timeout=self._wh_draw_some)
            self._wh_draw_timer.start()
            return
        if item.source == "mine":
            give(_pixmap(self.warehouse.mine_thumb(item)))
            return
        self.warehouse.thumb(item, lambda data: give(_pixmap(data)))

    def _wh_draw_some(self):
        from .designs_panel import design_pixmap

        t0 = time.perf_counter()
        while self._wh_draw and time.perf_counter() - t0 < 0.03:
            key, side, give = self._wh_draw.pop(0)
            try:
                give(design_pixmap(key, side, 2.0))
            except (KeyError, RuntimeError, ValueError):
                pass
        if self._wh_draw:
            self._wh_draw_timer.start()

    # ------------------------------------------------------------------ using an item
    def use_warehouse_item(self, item) -> bool:
        """Put *item* on the cursor: a design or a saved model straight away, a model file once it is here (a Poly
        Haven model downloads once)."""
        self._wh_state()
        if getattr(self, "is_presenting", False):
            return False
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
            self._wh_say(text)
            self._hint(text)
            return
        self._wh_load(item, path)

    def _wh_load(self, item, path, quiet: bool = False) -> bool:
        QtWidgets.QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            parts, size = wh.model_parts(path)
        except ValueError as e:
            QtWidgets.QApplication.restoreOverrideCursor()
            self._wh_say(str(e))
            if not quiet:
                self.error(str(e))
            return False
        except Exception as e:  # noqa: BLE001 - an old .skp with no SketchUp SDK, or a broken file
            QtWidgets.QApplication.restoreOverrideCursor()
            text = (f"{Path(path).name} is from SketchUp 2020 or older: download it again as SketchUp 2021 or newer, "
                    "Collada (.dae) or Google Earth (.kmz), or set up the SketchUp SDK (☰ File › SketchUp files…)."
                    if type(e).__name__ == "SketchUpUnavailable" else f"{Path(path).name} can't be read: {e}")
            self._wh_say(text)
            if not quiet:
                self.error(text)
            return False
        QtWidgets.QApplication.restoreOverrideCursor()
        self._wh_models[item.key] = (parts, size)
        while len(self._wh_models) > KEPT_MODELS:
            self._wh_models.pop(next(iter(self._wh_models)))
        if item.source in ("files", "folder") and not self.warehouse.has_thumb(item):
            from .communitytools import _png_of

            pm = parts_pixmap(parts, 128)
            if not pm.isNull():
                self.warehouse.keep_thumb(item, _png_of(pm))
                self._wh_pics.pop((item.key, False), None)
                self._wh_pics.pop((item.key, True), None)
                for b in self._wh_browsers():
                    b.search()
        return self.start_warehouse_placing(item, parts, size)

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
        try:
            g = wh.place(self.project, item, parts, point, normal, parent=getattr(self, "edit_context", None))
        except ValueError as e:
            self._hint(str(e))
            return False
        if not keep:
            self.set_mode("select")
            self._wh_place = None
        self._after_model_change()
        self.select_group(g.id)
        self._hint(f"{item.name} placed (a copy of the component '{g.definition}') · Ctrl+Z takes it back"
                   + (" · click to place another" if keep else ""))
        return True

    # ------------------------------------------------------------------ My warehouse
    def save_to_my_warehouse(self, name: str | None = None) -> Path | None:
        """Keep the selection in My warehouse (a component preset, as a shared one; its picture drawn here)."""
        from .communitytools import _png_of

        self._wh_state()
        bids, mids = self._selection()
        if not bids and not mids:
            self.error("Select what to keep first: a building, a group, a component or a model.")
            return None
        prj = self.project
        kind = pu.share_kind(prj, bids, mids)
        default, category = self._share_names(kind, bids, mids)
        if name is None:
            name, ok = QtWidgets.QInputDialog.getText(self, "Save to My warehouse", "Name in My warehouse:",
                                                      text=default)
            if not ok:
                return None
        name = str(name).strip()[:pr.MAX_NAME] or default
        info = {"name": name, "category": category, "description": "", "tags": [],
                "author": self._community_author()}
        try:
            data = pu.make_preset(prj, bids, mids, info, _png_of(self._share_thumb(kind, bids, mids)))
            path = self.warehouse.save_mine(name, data)
        except (pr.PresetError, ValueError, OSError) as e:
            self.error(f"{name} can't be kept in My warehouse: {e}")
            return None
        self._wh_pics.pop((f"mine:{path.name}", False), None)
        for b in self._wh_browsers():
            b.search()
        self.statusBar().showMessage(f"Saved {name} in My warehouse: place it in any design from the 3D Warehouse")
        return path

    def remove_warehouse_item(self, item) -> bool:
        self._wh_state()
        if not self.warehouse.remove(item):
            return False
        self._wh_models.pop(item.key, None)
        for big in (False, True):
            self._wh_pics.pop((item.key, big), None)
        for b in self._wh_browsers():
            b.search()
        self.statusBar().showMessage(f"Removed {item.name} from this PC")
        return True

    # ------------------------------------------------------------------ files: by hand, and from SketchUp's 3D Warehouse
    def bring_in_warehouse_file(self, path, origin: str = "a file", quiet: bool = False) -> bool:
        """Keep model file *path* in the warehouse (Downloaded) and put it on the cursor."""
        self._wh_state()
        try:
            item = self.warehouse.add_file(path, origin)
        except ValueError as e:
            self._wh_say(str(e))
            if not quiet:
                self.error(str(e))
            return False
        ok = self._wh_load(item, Path(item.path), quiet=quiet)
        if not ok:  # not a model this app reads: not kept either
            self.warehouse.remove(item)
        for b in self._wh_browsers():
            b.search()
            if ok:
                b.select_key(item.key)
        if ok and origin == wh.SKETCHUP:
            self.statusBar().showMessage(f"Brought in {Path(path).name} from SketchUp's 3D Warehouse: click where it "
                                         "goes")
        return ok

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
