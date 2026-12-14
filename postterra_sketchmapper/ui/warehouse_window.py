"""The 3D Warehouse window (File › 3D Warehouse…, View › 3D Warehouse…, the panel tray's 3D Warehouse panel and the
Components panel's Get models… button): search ready-made models with pictures and put one in the design.

* WarehouseBrowser: a search box, the places models come from, tiles with pictures (Poly Haven's own, a preset's
  picture, a design's drawing, or a drawing of a model file once it was read) and a status line. The tray panel
  uses a small one; double-click (or a click in the small one) places a model.
* WarehouseWindow: the browser, the chosen model's details (picture, who made it, licence, size, triangles,
  Place in model / Web page / Remove from this PC) and the SketchUp 3D Warehouse page: a search there in the
  user's browser, or inside the app (ui/warehouse_web.py, only when Qt WebEngine is installed), and the Downloads
  folder watched for what the user downloads.

The window holds no warehouse logic of its own: *host* (the main window, ui/warehousetools.py WarehouseTools)
gives ``warehouse`` (warehouse.Warehouse), ``_wh_picture(item, done(pixmap))`` and the actions."""
from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from .. import warehouse as wh

PAGE = 60  # tiles shown at a time (More, or scrolling to the end, shows the next ones)
TYPING_MS = 300  # a search starts this long after the last key typed
PLACES = (  # source, label, tip
    (None, "All models", "Search everything at once"),
    ("polyhaven", "Free models (Poly Haven)", "About 500 free CC0 models: furniture, plants, lights, props, rocks"),
    ("mine", "My warehouse", "What you saved with Save to My warehouse"),
    ("files", "Downloaded", "Model files you brought in or downloaded from SketchUp's 3D Warehouse"),
    ("folder", "Model library", "Model files in your Model library folder"),
    ("designs", "Designs", "The app's own doors, windows, stairs, ready buildings, roofs and more"),
)
SKETCHUP_PAGE = "sketchup"
COMMUNITY_PAGE = "community"  # models other people shared (community_panel.CommunityView)
KIND = "designs:"  # a place that shows one kind of the app's designs: "designs:Church", "designs:Longhouse"


def kind_places() -> list:
    """(source, label, tip, indented) of the kinds that get their own place under Designs: Church, then a Sarawak
    heading (source None) over each Sarawak kind that has pieces yet."""
    from .. import design_sarawak as sw
    from .. import designs as ds

    out = [(KIND + "Church", "Church", "Crosses, Gothic windows, buttresses and the other church pieces", False)]
    built = [k for k in sw.KINDS if k in ds.CATEGORIES]
    if built:
        out.append((None, "Sarawak", "Ready-made pieces of Sarawak's buildings", False))
        out += [(KIND + k, k, f"Sarawak's {k} pieces", True) for k in built]
    return out


def _place_label(source) -> str:
    if isinstance(source, str) and source.startswith(KIND):
        return source[len(KIND):]
    return next((label for s, label, _t in PLACES if s == source), "")
BADGE = {"polyhaven": "Poly Haven", "mine": "Mine", "files": "Downloaded", "folder": "Library", "designs": "Design"}


_PLACEHOLDERS: dict = {}


def placeholder(item: wh.Item, side: int) -> QtGui.QPixmap:
    """A plain tile picture until the real one is there: a soft square with the file kind or the source (drawn once
    for each word and size)."""
    word = item.category if item.source in ("files", "folder") and item.category else BADGE.get(item.source, "")
    key = (word[:12], side)
    pm = _PLACEHOLDERS.get(key)
    if pm is None:
        pm = _PLACEHOLDERS[key] = _draw_placeholder(word[:12], side)
    return pm


def _draw_placeholder(word: str, side: int) -> QtGui.QPixmap:
    dpr = 2.0
    pm = QtGui.QPixmap(int(side * dpr), int(side * dpr))
    pm.setDevicePixelRatio(dpr)
    pm.fill(Qt.transparent)
    p = QtGui.QPainter(pm)
    p.setRenderHint(QtGui.QPainter.Antialiasing)
    p.setPen(Qt.NoPen)
    p.setBrush(QtGui.QColor(214, 222, 232))
    p.drawRoundedRect(QtCore.QRectF(2, 2, side - 4, side - 4), side * 0.12, side * 0.12)
    p.setPen(QtGui.QColor(92, 104, 120))
    f = p.font()
    f.setPixelSize(max(9, side // 7))
    f.setBold(True)
    p.setFont(f)
    p.drawText(QtCore.QRectF(0, 0, side, side), Qt.AlignCenter, word)
    p.end()
    return pm


def size_text(item: wh.Item) -> str:
    if len(item.size_m) >= 3 and max(item.size_m) > 0:
        return " × ".join(f"{s:.2f}".rstrip("0").rstrip(".") for s in item.size_m[:3]) + " m"
    return ""


class WarehouseBrowser(QtWidgets.QWidget):
    """Search and tiles. *compact*: the tray panel's small one (no place buttons, smaller tiles)."""

    chosen = QtCore.Signal(object)  # an Item to place
    current_changed = QtCore.Signal(object)  # the Item under the cursor, or None

    def __init__(self, host, compact: bool = False, parent=None):
        super().__init__(parent)
        self.setObjectName("WarehouseBrowserCompact" if compact else "WarehouseBrowser")
        self.host = host
        self.compact = compact
        self.source = None
        self._found: list = []
        self._shown = 0
        self._items: dict = {}
        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(6)
        row = QtWidgets.QHBoxLayout()
        self.search_edit = QtWidgets.QLineEdit()
        self.search_edit.setObjectName("WarehouseSearch")
        self.search_edit.setPlaceholderText("Search: chair, tree, lamp, sofa, car, door…" if not compact
                                            else "Search models…")
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.returnPressed.connect(lambda: self.search())
        self._typing = QtCore.QTimer(self, singleShot=True, interval=TYPING_MS, timeout=lambda: self.search())
        self.search_edit.textEdited.connect(lambda _t: self._typing.start())  # searches as you type
        row.addWidget(self.search_edit, 1)
        self.search_btn = QtWidgets.QPushButton("Search")
        self.search_btn.setAutoDefault(False)
        self.search_btn.clicked.connect(lambda: self.search())
        row.addWidget(self.search_btn)
        v.addLayout(row)
        self.list = QtWidgets.QListWidget()
        self.list.setObjectName("WarehouseTiles")
        self.list.setViewMode(QtWidgets.QListView.IconMode)
        side = 56 if compact else 104
        self.icon_side = side
        self.list.setIconSize(QtCore.QSize(side, side))
        self.list.setGridSize(QtCore.QSize(side + 30, side + 40) if compact else QtCore.QSize(side + 40, side + 46))
        self.list.setResizeMode(QtWidgets.QListView.Adjust)
        self.list.setMovement(QtWidgets.QListView.Static)
        self.list.setWordWrap(True)
        self.list.setUniformItemSizes(True)
        self.list.setMinimumHeight(170 if compact else 300)
        self.list.currentItemChanged.connect(lambda cur, _prev: self.current_changed.emit(self._item_of(cur)))
        self.list.itemDoubleClicked.connect(lambda it: self._choose(it))
        if compact:
            self.list.itemClicked.connect(lambda it: self._choose(it))
        self.list.verticalScrollBar().valueChanged.connect(self._scrolled)
        v.addWidget(self.list, 1)
        bottom = QtWidgets.QHBoxLayout()
        self.status = QtWidgets.QLabel("")
        self.status.setObjectName("WarehouseStatus")
        self.status.setWordWrap(True)
        self.status.setProperty("muted", True)
        bottom.addWidget(self.status, 1)
        self.more_btn = QtWidgets.QPushButton("More")
        self.more_btn.setAutoDefault(False)
        self.more_btn.setVisible(False)
        self.more_btn.clicked.connect(self.show_more)
        bottom.addWidget(self.more_btn)
        v.addLayout(bottom)
        self._stale = False

    def refresh(self):
        """Search again (now when shown, else when next shown: a hidden panel makes no pictures)."""
        if self.isVisible():
            self.search()
        else:
            self._stale = True

    def showEvent(self, event):
        super().showEvent(event)
        if self._stale:
            QtCore.QTimer.singleShot(0, self.search)

    def _scrolled(self, value):
        bar = self.list.verticalScrollBar()
        if self._shown < len(self._found) and value >= bar.maximum() - self.icon_side:
            self.show_more()  # the next tiles come as the list reaches its end

    # ------------------------------------------------------------------ searching
    def set_source(self, source):
        self.source = source
        self.search()

    def search(self, text: str | None = None):
        """Show the items of the chosen place matching *text* (default: the search box)."""
        if text is not None and text != self.search_edit.text():
            self.search_edit.setText(text)
        self._typing.stop()
        self._stale = False
        q = self.search_edit.text().strip()
        kind = self.source[len(KIND):] if isinstance(self.source, str) and self.source.startswith(KIND) else None
        sources = None if self.source is None else ("designs",) if kind else (self.source,)
        items = self.host.warehouse.items(sources)
        if kind:  # the kind as the Designs panel shows it (Church also shows the Gothic doors and windows)
            from .. import designs as ds

            keys = {f"design:{d.key}" for d in ds.in_category(kind)}
            items = [it for it in items if it.key in keys]
        self._found = wh.search(items, q, sources)
        self.list.clear()
        self._items = {}
        self._shown = 0
        self.show_more()
        self._say(q)

    def show_more(self):
        start, end = self._shown, min(len(self._found), self._shown + PAGE)
        if start >= end:
            self.more_btn.setVisible(False)
            return
        new_page = getattr(self.host, "_wh_new_page", None)
        if new_page is not None:
            new_page()
        self.list.setUpdatesEnabled(False)
        for it in self._found[start:end]:
            item = QtWidgets.QListWidgetItem(QtGui.QIcon(placeholder(it, self.icon_side)), it.name)
            item.setData(Qt.UserRole, it.key)
            tip = [it.name, it.credit]
            if size_text(it):
                tip.append(size_text(it))
            if it.triangles:
                tip.append(f"{it.triangles:,} triangles")
            item.setToolTip(" · ".join(tip))
            self.list.addItem(item)
            self._items[it.key] = it
            self.host._wh_picture(it, lambda pm, item=item: self._set_picture(item, pm))
        self.list.setUpdatesEnabled(True)
        self._shown = end
        self.more_btn.setVisible(self._shown < len(self._found))
        if start == 0 and self.list.count():
            self.list.setCurrentRow(0)

    def _set_picture(self, item, pm):
        if pm is None or pm.isNull():
            return
        try:
            item.setIcon(QtGui.QIcon(pm))
        except RuntimeError:  # a new search cleared the list meanwhile
            pass

    def _say(self, q):
        n = len(self._found)
        where = _place_label(self.source)
        note = getattr(self.host, "_wh_list_note", "")
        if self.source == "polyhaven" and not self.host.warehouse.polyhaven_items():
            text = note or "Poly Haven's list is not here yet."
        elif n:
            text = f"{n} model{'s' if n != 1 else ''}" + (f" for “{q}”" if q else "") + \
                   ("" if self.source is None else f" in {where}") + \
                   (": click one to place it" if self.compact else ": double-click or Place in model")
        else:
            text = f"Nothing found for “{q}”" if q else f"Nothing in {where} yet."
        if note and self.source is None:
            text += " · " + note.split(":")[0] + ": Poly Haven's free models are left out for now."
        self.status.setText(text)

    def note(self, text: str):
        self.status.setText(text)

    # ------------------------------------------------------------------ what is there
    def _item_of(self, list_item):
        return None if list_item is None else self._items.get(list_item.data(Qt.UserRole))

    def current(self):
        return self._item_of(self.list.currentItem())

    def shown(self) -> list:
        return [self.list.item(i).data(Qt.UserRole) for i in range(self.list.count())]

    def select_key(self, key: str) -> bool:
        for i in range(self.list.count()):
            if self.list.item(i).data(Qt.UserRole) == key:
                self.list.setCurrentRow(i)
                return True
        return False

    def _choose(self, list_item):
        it = self._item_of(list_item)
        if it is not None:
            self.chosen.emit(it)


class WarehouseWindow(QtWidgets.QDialog):
    """The 3D Warehouse window: places on the left, the browser (or the SketchUp 3D Warehouse page) in the middle,
    the chosen model on the right."""

    def __init__(self, host, parent=None, query: str = ""):
        super().__init__(parent)
        self.setObjectName("WarehouseWindow")
        self.setWindowTitle("3D Warehouse")
        self.setModal(False)
        self.resize(1100, 720)
        self.host = host
        self.web = None
        outer = QtWidgets.QVBoxLayout(self)
        head = QtWidgets.QHBoxLayout()
        title = QtWidgets.QLabel("3D Warehouse")
        f = title.font()
        f.setPointSizeF(f.pointSizeF() * 1.6)
        f.setBold(True)
        title.setFont(f)
        head.addWidget(title)
        sub = QtWidgets.QLabel("Ready-made models to put in your design")
        sub.setProperty("muted", True)
        head.addWidget(sub, 1, Qt.AlignBottom)
        outer.addLayout(head)

        body = QtWidgets.QHBoxLayout()
        self.places = QtWidgets.QListWidget()
        self.places.setObjectName("WarehousePlaces")
        self.places.setFixedWidth(210)
        for source, label, tip in PLACES:
            it = QtWidgets.QListWidgetItem(label)
            it.setData(Qt.UserRole, source)
            it.setToolTip(tip)
            self.places.addItem(it)
        com = QtWidgets.QListWidgetItem("Community")
        com.setData(Qt.UserRole, COMMUNITY_PAGE)
        com.setToolTip("Models other SketchMapper users shared with everyone: click one to place it")
        self.places.addItem(com)

        def gap():
            sep = QtWidgets.QListWidgetItem("")
            sep.setFlags(Qt.NoItemFlags)
            sep.setSizeHint(QtCore.QSize(10, 10))
            self.places.addItem(sep)

        gap()
        for source, label, tip, indented in kind_places():
            it = QtWidgets.QListWidgetItem(("      " if indented else "") + label)
            it.setToolTip(tip)
            if source is None:  # a heading over the kinds under it
                it.setFlags(Qt.ItemIsEnabled)
                font = it.font()
                font.setBold(True)
                it.setFont(font)
            else:
                it.setData(Qt.UserRole, source)
            self.places.addItem(it)
        gap()
        su = QtWidgets.QListWidgetItem("SketchUp 3D Warehouse ↗")
        su.setData(Qt.UserRole, SKETCHUP_PAGE)
        su.setToolTip("Trimble's 3D Warehouse: search it in your browser (or here) with your own Trimble ID; what "
                      "you download comes in by itself")
        self.places.addItem(su)
        self.places.currentItemChanged.connect(lambda cur, _p: self._place_changed(cur))
        body.addWidget(self.places)

        self.stack = QtWidgets.QStackedWidget()
        self.browser = WarehouseBrowser(host)
        self.browser.chosen.connect(lambda it: host.use_warehouse_item(it))
        self.browser.current_changed.connect(self._show_details)
        self.stack.addWidget(self.browser)
        self.sketchup_page = self._make_sketchup_page()
        self.stack.addWidget(self.sketchup_page)
        from .community_panel import CommunityView

        self.community_page = CommunityView()
        self.community_page.refresh_clicked.connect(lambda: host.refresh_community(force=True))
        self.community_page.chosen.connect(lambda e: host.start_preset(e))
        self.community_page.share_clicked.connect(lambda: host.share_selection())
        self.community_page.remove_clicked.connect(lambda e: host._remove_community_download(e))
        self.stack.addWidget(self.community_page)
        body.addWidget(self.stack, 1)

        self.details = self._make_details()
        body.addWidget(self.details)
        outer.addLayout(body, 1)

        foot = QtWidgets.QHBoxLayout()
        self.save_btn = QtWidgets.QPushButton("Save selection to My warehouse…")
        self.save_btn.setToolTip("Keep what is selected (a building, group, component or model) in My warehouse, to "
                                 "place it in any design")
        self.save_btn.clicked.connect(lambda: host.save_to_my_warehouse())
        foot.addWidget(self.save_btn)
        self.share_btn = QtWidgets.QPushButton("Share to the community…")
        self.share_btn.setToolTip("Share what is selected with every SketchMapper user (Community)")
        self.share_btn.clicked.connect(lambda: host.share_selection())
        foot.addWidget(self.share_btn)
        self.file_btn = QtWidgets.QPushButton("Bring in a file…")
        self.file_btn.setToolTip("Add a model file (.skp, .dae, .kmz, .glb, .obj, .zip …) to Downloaded and place it")
        self.file_btn.clicked.connect(lambda: host.bring_in_warehouse_file_dialog())
        foot.addWidget(self.file_btn)
        self.refresh_btn = QtWidgets.QPushButton("Refresh")
        self.refresh_btn.setToolTip("Fetch Poly Haven's list again and look in the folders again")
        self.refresh_btn.clicked.connect(lambda: host.refresh_warehouse(force=True))
        foot.addWidget(self.refresh_btn)
        foot.addStretch(1)
        self.credit = QtWidgets.QLabel(f'<a href="{wh.PH_SITE}">{wh.PH_CREDIT}</a> · SketchUp 3D Warehouse is '
                                       "Trimble's")
        self.credit.setObjectName("WarehouseCredit")
        self.credit.setOpenExternalLinks(True)
        self.credit.setProperty("muted", True)
        foot.addWidget(self.credit)
        outer.addLayout(foot)
        self.browser.search_edit.setText(query or "")  # the first search is the one asked for (made once)
        self.places.setCurrentRow(0)

    # ------------------------------------------------------------------ the parts of the window
    def _make_details(self) -> QtWidgets.QWidget:
        box = QtWidgets.QFrame()
        box.setObjectName("WarehouseDetails")
        box.setFixedWidth(270)
        v = QtWidgets.QVBoxLayout(box)
        v.setContentsMargins(8, 0, 0, 0)
        self.d_picture = QtWidgets.QLabel()
        self.d_picture.setFixedSize(256, 256)
        self.d_picture.setAlignment(Qt.AlignCenter)
        v.addWidget(self.d_picture, 0, Qt.AlignHCenter)
        self.d_name = QtWidgets.QLabel()
        self.d_name.setWordWrap(True)
        f = self.d_name.font()
        f.setBold(True)
        f.setPointSizeF(f.pointSizeF() * 1.2)
        self.d_name.setFont(f)
        v.addWidget(self.d_name)
        self.d_facts = QtWidgets.QLabel()
        self.d_facts.setWordWrap(True)
        self.d_facts.setTextFormat(Qt.PlainText)
        v.addWidget(self.d_facts)
        self.d_text = QtWidgets.QLabel()
        self.d_text.setWordWrap(True)
        self.d_text.setTextFormat(Qt.PlainText)
        self.d_text.setProperty("muted", True)
        v.addWidget(self.d_text)
        v.addStretch(1)
        self.place_btn = QtWidgets.QPushButton("Place in model")
        self.place_btn.setObjectName("WarehousePlace")
        self.place_btn.setDefault(True)
        self.place_btn.setToolTip("Then click the ground, a floor or a roof (Ctrl+click places more, Esc stops)")
        self.place_btn.clicked.connect(self._place_current)
        v.addWidget(self.place_btn)
        row = QtWidgets.QHBoxLayout()
        self.page_btn = QtWidgets.QPushButton("Web page")
        self.page_btn.clicked.connect(self._open_page)
        row.addWidget(self.page_btn)
        self.remove_btn = QtWidgets.QPushButton("Remove from this PC")
        self.remove_btn.clicked.connect(self._remove_current)
        row.addWidget(self.remove_btn)
        v.addLayout(row)
        self._show_details(None)
        return box

    def _make_sketchup_page(self) -> QtWidgets.QWidget:
        from . import warehouse_web as web

        page = QtWidgets.QWidget()
        page.setObjectName("WarehouseSketchUp")
        self.su_layout = v = QtWidgets.QVBoxLayout(page)
        v.setContentsMargins(4, 0, 4, 0)
        head = QtWidgets.QLabel("SketchUp 3D Warehouse")
        f = head.font()
        f.setBold(True)
        f.setPointSizeF(f.pointSizeF() * 1.3)
        head.setFont(f)
        v.addWidget(head)
        text = QtWidgets.QLabel(
            "Trimble's 3D Warehouse holds millions of SketchUp models. Other apps can't search it, and its downloads "
            "need your own Trimble ID, so SketchMapper opens it for you and takes in what you download: pick "
            "Download on a model's page (a SketchUp .skp, Collada .dae, Google Earth .kmz or .zip) and it comes in "
            "under Downloaded, ready to place.")
        text.setWordWrap(True)
        v.addWidget(text)
        row = QtWidgets.QHBoxLayout()
        self.su_search = QtWidgets.QLineEdit()
        self.su_search.setObjectName("SketchUpSearch")
        self.su_search.setPlaceholderText("Search 3D Warehouse: bench, car, tree, lamp post…")
        self.su_search.setClearButtonEnabled(True)
        self.su_search.returnPressed.connect(lambda: self.host.open_sketchup_warehouse(self.su_search.text()))
        row.addWidget(self.su_search, 1)
        self.su_browser_btn = QtWidgets.QPushButton("Search in my browser")
        self.su_browser_btn.setObjectName("SketchUpInBrowser")
        self.su_browser_btn.setToolTip("Opens the search in your own browser, where you are signed in to Trimble")
        self.su_browser_btn.clicked.connect(lambda: self.host.open_sketchup_warehouse(self.su_search.text()))
        row.addWidget(self.su_browser_btn)
        self.su_inside_btn = QtWidgets.QPushButton("Show it here")
        self.su_inside_btn.setObjectName("SketchUpInside")
        self.su_inside_btn.setVisible(web.available())
        self.su_inside_btn.setToolTip("3D Warehouse inside SketchMapper: sign in with your own Trimble ID; a download "
                                      "comes straight in. If signing in doesn't work here, use your browser.")
        self.su_inside_btn.clicked.connect(lambda: self.show_web(self.su_search.text()))
        row.addWidget(self.su_inside_btn)
        v.addLayout(row)
        self.watch_box = QtWidgets.QCheckBox()
        self.watch_box.setObjectName("WatchDownloads")
        self.watch_box.setChecked(True)
        self.watch_box.toggled.connect(lambda on: self.host._wh_watch_box(on))
        v.addWidget(self.watch_box)
        self.su_note = QtWidgets.QLabel(
            "SketchUp 2021 and newer .skp files open as they are. For an older model pick Collada (.dae) or Google "
            "Earth (.kmz) when you download, or set up the SketchUp SDK (☰ File › SketchUp files…).")
        self.su_note.setWordWrap(True)
        self.su_note.setProperty("muted", True)
        v.addWidget(self.su_note)
        self.su_status = QtWidgets.QLabel("")
        self.su_status.setObjectName("SketchUpStatus")
        self.su_status.setWordWrap(True)
        v.addWidget(self.su_status)
        self.su_holder = QtWidgets.QVBoxLayout()
        v.addLayout(self.su_holder, 1)
        v.addStretch(0)
        return page

    def set_watch_text(self, folder, on: bool):
        self.watch_box.blockSignals(True)
        self.watch_box.setChecked(on)
        self.watch_box.blockSignals(False)
        self.watch_box.setText(f"Watch my Downloads folder ({folder}) and bring in new models")

    def show_web(self, query: str = "") -> bool:
        """3D Warehouse inside the window (Qt WebEngine); False when it is not installed."""
        from . import warehouse_web as web

        if not web.available():
            return False
        if self.web is None:
            self.web = web.WarehouseWeb(self.host.warehouse.folder, web.search_url(query), self)
            self.web.downloaded.connect(lambda path: self.host.bring_in_warehouse_file(path, wh.SKETCHUP))
            self.web.note.connect(self.su_status.setText)
            self.su_holder.addWidget(self.web, 1)
            self.su_note.setVisible(False)
        else:
            self.web.go(web.search_url(query))
        self.web.show()
        return True

    # ------------------------------------------------------------------ places and details
    def _place_changed(self, cur):
        if cur is None:
            return
        source = cur.data(Qt.UserRole)
        if source == SKETCHUP_PAGE:
            self.stack.setCurrentWidget(self.sketchup_page)
            self.details.setVisible(False)
            if self.browser.search_edit.text().strip():  # the SketchUp search follows the last search here
                self.su_search.setText(self.browser.search_edit.text().strip())
            return
        if source == COMMUNITY_PAGE:
            self.stack.setCurrentWidget(self.community_page)
            self.details.setVisible(False)
            self.host.refresh_community()
            return
        self.stack.setCurrentWidget(self.browser)
        self.details.setVisible(True)
        self.browser.set_source(source)

    def open_place(self, source):
        for i in range(self.places.count()):
            if self.places.item(i).data(Qt.UserRole) == source and self.places.item(i).flags() & Qt.ItemIsEnabled:
                self.places.setCurrentRow(i)
                return True
        return False

    def _show_details(self, it):
        self._current = it
        has = it is not None
        for w in (self.place_btn, self.page_btn, self.remove_btn):
            w.setEnabled(has)
        if not has:
            self.d_picture.setPixmap(QtGui.QPixmap())
            self.d_name.setText("")
            self.d_facts.setText("Pick a model to see it here.")
            self.d_text.setText("")
            return
        self.d_name.setText(it.name)
        facts = [it.credit]
        if it.category:
            facts.append(it.category)
        if size_text(it):
            facts.append(f"Size {size_text(it)}")
        if it.triangles:
            facts.append(f"{it.triangles:,} triangles")
        kept = self.host.warehouse.downloaded(it) is not None if it.source in ("polyhaven", "files", "mine",
                                                                                "folder") else False
        if it.source == "polyhaven":
            facts.append("Downloaded: places with no internet" if kept else "Downloads once when placed (CC0)")
        self.d_facts.setText("\n".join(facts))
        self.d_text.setText(it.description[:400])
        self.page_btn.setEnabled(bool(it.page))
        self.remove_btn.setEnabled(it.source in ("mine", "files") or (it.source == "polyhaven" and kept))
        self.d_picture.setPixmap(placeholder(it, 220))
        self.host._wh_picture(it, lambda pm, key=it.key: self._detail_picture(key, pm), big=True)

    def _detail_picture(self, key, pm):
        cur = getattr(self, "_current", None)
        if cur is None or cur.key != key or pm is None or pm.isNull():
            return
        side = 240 * pm.devicePixelRatio()
        if pm.width() > side or pm.height() > side:
            pm = pm.scaled(QtCore.QSize(240, 240) * pm.devicePixelRatio(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.d_picture.setPixmap(pm)

    def current(self):
        return getattr(self, "_current", None)

    def _place_current(self):
        it = self.current()
        if it is not None:
            self.host.use_warehouse_item(it)

    def _open_page(self):
        it = self.current()
        if it is not None and it.page:
            QtGui.QDesktopServices.openUrl(QtCore.QUrl(it.page))

    def _remove_current(self):
        it = self.current()
        if it is not None:
            self.host.remove_warehouse_item(it)
