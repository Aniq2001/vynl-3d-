"""The Textures box of the Scene panel (a part of the main window, in ui/more_tools.PARTS): with the Paint Bucket, every
texture copied (a piece of the map, a whole map photo, a face's own texture) shows here as a picture, as SketchUp's
Materials tray shows the model's materials. A click on a picture paints with it again; right-click › Remove drops it.
Beside the pictures, always there: No texture (Default), as the owner drew it on 18 December. Faces clicked with it
lose their paint (the plain building), a 3D model takes back its own texture (IngeTrazo's Default material,
ui/inge_paint.py).
After the copies come your own pictures (Own picture…, or Materials › Image… and Folder…): they are kept, so they are
there the next time as well. Right-click one for its size.
Under them, Colours: plain colours to paint with in one click, and More… for any other (the owner's sketch of
18 December, the empty space under the pictures).

It sits under the Scene list and shows only while the Paint Bucket is the tool (the owner's sketch of 18 December).
Our own code."""
from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

MAX_TEXTURES = 24  # the oldest copy goes past this many
THUMB = 56  # pixels a side for each picture
SWATCH = 22  # pixels a side for each colour
# Plain colours, two rows of ten: greys, then warm, green, blue and the building colours (our own pick).
COLOURS = (
    ((255, 255, 255), "White"), ((217, 217, 214), "Light grey"), ((166, 166, 162), "Grey"),
    ((96, 96, 94), "Dark grey"), ((30, 30, 30), "Black"), ((178, 58, 44), "Brick red"), ((226, 60, 50), "Red"),
    ((240, 140, 40), "Orange"), ((247, 205, 60), "Yellow"), ((230, 212, 170), "Sand"),
    ((150, 205, 120), "Light green"), ((60, 150, 70), "Green"), ((40, 140, 140), "Teal"),
    ((150, 200, 240), "Sky blue"), ((50, 110, 210), "Blue"), ((30, 50, 110), "Navy"), ((130, 80, 170), "Purple"),
    ((240, 150, 180), "Pink"), ((120, 80, 50), "Brown"), ((200, 150, 100), "Wood"),
)


def _no_texture_pixmap(size: int) -> QtGui.QPixmap:
    """A plain light tile crossed by a red line: No texture."""
    pm = QtGui.QPixmap(size, size)
    pm.fill(QtGui.QColor(236, 236, 236))
    p = QtGui.QPainter(pm)
    p.setRenderHint(QtGui.QPainter.Antialiasing)
    p.setPen(QtGui.QPen(QtGui.QColor(150, 150, 150), 1))
    p.drawRect(0, 0, size - 1, size - 1)
    p.setPen(QtGui.QPen(QtGui.QColor(210, 40, 40), max(2, size // 14)))
    m = size // 6
    p.drawLine(size - m, m, m, size - m)
    p.end()
    return pm


def _picture_icon(image) -> QtGui.QIcon:
    """The picture as it is, also while it is the one marked (Qt tints that one)."""
    from .mappaint import _rgb_swatch_pixmap

    pm = _rgb_swatch_pixmap(image, THUMB)
    icon = QtGui.QIcon(pm)
    icon.addPixmap(pm, QtGui.QIcon.Selected)
    return icon


class _FlowLayout(QtWidgets.QLayout):
    """Items left to right, on to the next row when the width runs out (the colours fit any panel width)."""

    def __init__(self, parent=None, gap: int = 4):
        super().__init__(parent)
        self._items, self._gap = [], gap
        self.setContentsMargins(0, 0, 0, 0)

    def addItem(self, item):
        self._items.append(item)

    def count(self):
        return len(self._items)

    def itemAt(self, i):
        return self._items[i] if 0 <= i < len(self._items) else None

    def takeAt(self, i):
        return self._items.pop(i) if 0 <= i < len(self._items) else None

    def expandingDirections(self):
        return Qt.Orientations()

    def hasHeightForWidth(self):
        return True

    def heightForWidth(self, w):
        return self._place(QtCore.QRect(0, 0, w, 0), move=False)

    def setGeometry(self, rect):
        super().setGeometry(rect)
        self._place(rect, move=True)

    def sizeHint(self):
        return self.minimumSize()

    def minimumSize(self):
        s = QtCore.QSize()
        for it in self._items:
            s = s.expandedTo(it.minimumSize())
        return s

    def _place(self, rect, move: bool) -> int:
        x, y, row = rect.x(), rect.y(), 0
        for it in self._items:
            hint = it.sizeHint()
            if x > rect.x() and x + hint.width() > rect.right() + 1:
                x, y, row = rect.x(), y + row + self._gap, 0
            if move:
                it.setGeometry(QtCore.QRect(QtCore.QPoint(x, y), hint))
            x += hint.width() + self._gap
            row = max(row, hint.height())
        return y + row - rect.y()


class PaintTexturesPart:
    _ptx_box = None  # the Textures box (QGroupBox) in the Scene panel
    _ptx_list = None  # its QListWidget of pictures

    def _install_paint_textures(self) -> tuple:
        self._ptx_entries = []  # [(sample, map piece or None)], newest first
        self._ptx_own = []  # after them in the list: the keys of the own pictures (user_materials.py), newest first
        self._ptx_copy = None  # (the copy taken last, what the Paint Bucket held then: _ptx_paint)
        self._ptx_synced = None  # the _copied_texture that was put in the list last
        self._ptx_icons = {}  # sha256 -> its picture
        tree = getattr(self, "scene_tree", None)
        page = tree.parentWidget() if tree is not None else None
        lay = page.layout() if page is not None else None
        if lay is None:
            return [], {}
        box = QtWidgets.QGroupBox("Textures")
        v = QtWidgets.QVBoxLayout(box)
        v.setContentsMargins(6, 6, 6, 6)
        v.setSpacing(4)
        lst = QtWidgets.QListWidget()
        lst.setViewMode(QtWidgets.QListView.IconMode)
        lst.setIconSize(QtCore.QSize(THUMB, THUMB))
        lst.setGridSize(QtCore.QSize(THUMB + 10, THUMB + 10))
        lst.setResizeMode(QtWidgets.QListView.Adjust)
        lst.setMovement(QtWidgets.QListView.Static)
        lst.setWrapping(True)
        lst.setUniformItemSizes(True)
        lst.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        lst.setMinimumHeight(THUMB + 16)
        lst.setMaximumHeight(2 * (THUMB + 10) + 8)
        lst.setContextMenuPolicy(Qt.CustomContextMenu)
        lst.itemClicked.connect(self._ptx_clicked)
        lst.customContextMenuRequested.connect(self._ptx_menu)
        note = QtWidgets.QLabel("Copy a map or a face with the Paint Bucket, or add your own picture: it shows here. "
                                "Click one to paint with it.")
        note.setWordWrap(True)
        note.setProperty("muted", True)
        none = QtWidgets.QToolButton()
        none.setText("No texture\n(Default)")
        none.setIcon(QtGui.QIcon(_no_texture_pixmap(THUMB)))
        none.setIconSize(QtCore.QSize(THUMB, THUMB))
        none.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
        none.setCheckable(True)
        none.setAutoRaise(True)
        none.setToolTip("No texture (Default) · click, then click faces to take their paint off (the plain building) "
                        "or 3D models to bring back their own texture · Ctrl / Shift for more faces")
        none.clicked.connect(lambda _=False: self.use_no_texture())
        own = QtWidgets.QPushButton("Own picture…")
        own.setToolTip("Paint with your own pictures (a photo of brick, tiles, a front…): choose one or more files. "
                       "They stay here for the next time")
        own.clicked.connect(lambda _=False: self.pick_own_pictures())
        self._ptx_own_button = own
        colours = QtWidgets.QWidget()
        cv = QtWidgets.QVBoxLayout(colours)
        cv.setContentsMargins(0, 2, 0, 0)
        cv.setSpacing(3)
        head = QtWidgets.QLabel("Colours")
        head.setProperty("muted", True)
        cv.addWidget(head)
        flow_box = QtWidgets.QWidget()
        sp = QtWidgets.QSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Preferred)
        sp.setHeightForWidth(True)
        flow_box.setSizePolicy(sp)
        flow = _FlowLayout(flow_box)
        cv.addWidget(flow_box)
        group = QtWidgets.QButtonGroup(colours)
        group.setExclusive(False)  # none pressed while a texture paints
        self._ptx_swatches = []
        for i, (rgb, name) in enumerate(COLOURS):
            b = QtWidgets.QToolButton()
            b.setCheckable(True)
            b.setFixedSize(SWATCH + 4, SWATCH + 4)
            b.setToolTip(f"{name} · click, then click faces to paint them this colour")
            b.setAccessibleName(f"Colour {name}")
            b.setStyleSheet(self._ptx_swatch_css(rgb))
            b.clicked.connect(lambda _=False, c=rgb: self.use_paint_colour(c))
            group.addButton(b)
            flow.addWidget(b)
            self._ptx_swatches.append((rgb, b))
        more = QtWidgets.QToolButton()
        more.setText("More…")
        more.setAutoRaise(True)
        more.setToolTip("Any other colour: pick it, then click faces to paint them")
        more.setFixedHeight(SWATCH + 4)
        more.clicked.connect(lambda _=False: self._ptx_more_colours())
        flow.addWidget(more)
        self._ptx_colours = colours
        row = QtWidgets.QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)
        row.addWidget(lst, 1)
        beside = QtWidgets.QVBoxLayout()
        beside.setSpacing(4)
        beside.addWidget(none, 0, Qt.AlignHCenter)
        beside.addWidget(own)
        beside.addStretch(1)
        row.addLayout(beside)
        v.addLayout(row)
        v.addWidget(colours)
        v.addWidget(note)
        self._ptx_none = none
        if hasattr(self, "t_source"):  # a material chosen: No texture is no longer the paint
            self.t_source.currentTextChanged.connect(lambda _t: self._ptx_sync_none())
        box.setSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Maximum)  # the Scene list keeps the room
        self._ptx_note = note
        idx = lay.indexOf(tree)
        lay.insertWidget(idx + 1 if idx >= 0 else lay.count(), box)
        if idx >= 0:
            lay.setStretchFactor(tree, 1)
        box.setVisible(False)
        self._ptx_box, self._ptx_list = box, lst
        return [], {}

    # ------------------------------------------------------------------ shown with the Paint Bucket
    def _sticker_mode_changed(self, mode):
        super()._sticker_mode_changed(mode)
        self._ptx_show(mode == "paint")

    def _tool_chosen(self, mode):
        """B, or a Paint button: the Scene panel comes up by itself with the Textures box (the owner, 19 December)."""
        super()._tool_chosen(mode)
        if mode == "paint" and getattr(self, "click_mode", None) == "paint":
            self._ptx_pop_up()

    def _ptx_pop_up(self) -> None:
        """Show the Scene panel, on its Scene page, if it was closed, folded away or behind another panel. A panel
        with materials of its own that is already open there (Materials, the Default Tray) stays."""
        dock = getattr(self, "scene_dock", None)
        if self._ptx_box is None or dock is None or self.is_presenting:
            return
        if not dock.isVisibleTo(self):
            tray = getattr(self, "default_tray", None)
            if tray is not None and tray.isVisibleTo(self) and tray.side == dock.side:
                return
            if self.current_panel() == "materials" and self._same_column(dock, self.tray_dock):
                return
            self._scene_icon_clicked(True)
        if self.right_panel.active_page() != "scene":
            self.right_panel.set_page("scene", emit=True)

    def _ptx_show(self, on: bool):
        box = self._ptx_box
        if box is not None and box.isHidden() == bool(on):  # isHidden: its own flag (isVisible needs the window shown)
            if on and (self._user_material_library().reload() or self._ptx_own != self._ptx_own_keys()):
                self._refresh_user_material_items()  # another window of the app changed the pictures
            box.setVisible(bool(on))

    # ------------------------------------------------------------------ each copy is kept
    def _sync_copied_texture_ui(self) -> None:
        super()._sync_copied_texture_ui()
        sample = getattr(self, "_copied_texture", None)
        if sample is None or getattr(sample, "image", None) is None or self._ptx_list is None:
            return
        if sample is self._ptx_synced:  # nothing new was copied; one that was removed stays away
            self._ptx_sync_none()
            return
        self._ptx_synced = sample
        self._ptx_copy = sample, self._ptx_paint()
        piece = getattr(self, "_map_piece", None)
        if piece is not None and getattr(piece, "name", None) != getattr(sample, "label", None):
            piece = None  # the piece held is not this copy
        entries = self._ptx_entries
        for i, (s, p) in enumerate(entries):
            if s is sample or (p is not None and p is piece):
                self._ptx_copy = s, self._ptx_paint()
                if i:  # already there: it comes first again
                    entries.insert(0, entries.pop(i))
                    self._ptx_fill()
                self._ptx_sync_none()
                return
        entries.insert(0, (sample, piece))
        del entries[MAX_TEXTURES:]
        self._ptx_fill()

    def _ptx_took(self):
        """The copy is what the Paint Bucket holds from now on (also one that was held before)."""
        self._ptx_synced = None
        self._sync_copied_texture_ui()

    def _activate_copied_sample(self, sample, **k):
        super()._activate_copied_sample(sample, **k)
        self._ptx_took()

    def take_map_piece(self, piece) -> bool:
        ok = super().take_map_piece(piece)
        if ok:
            self._ptx_took()
        return ok

    def _ptx_own_keys(self) -> list:
        return [it.key for it in reversed(self._user_material_library().list_materials())]

    def _ptx_fill(self):
        lst = self._ptx_list
        lst.blockSignals(True)
        lst.clear()
        for sample, piece in self._ptx_entries:
            try:
                icon = _picture_icon(sample.preview_image(THUMB))
            except Exception:  # a picture that cannot be shown: its name still is
                icon = QtGui.QIcon()
            it = QtWidgets.QListWidgetItem(icon, "")
            what = "map piece" if piece is not None else ("map photo" if sample.is_projected else "texture")
            it.setToolTip(f"{sample.label} ({what}) · click to paint with it · right-click to remove")
            lst.addItem(it)
        lib = self._user_material_library()
        self._ptx_own = self._ptx_own_keys()
        icons, self._ptx_icons = self._ptx_icons, {}
        for key in self._ptx_own:
            which = lib.get(key).sha256 or key  # a key can become another picture's
            try:
                self._ptx_icons[which] = icons.get(which) or _picture_icon(lib.load_thumb(key))
            except Exception:
                self._ptx_icons[which] = QtGui.QIcon()
            it = QtWidgets.QListWidgetItem(self._ptx_icons[which], "")
            it.setToolTip(f"{lib.get(key).name} (your picture) · click to paint with it · right-click for its size or "
                          "to remove it")
            lst.addItem(it)
        lst.blockSignals(False)
        self._ptx_note.setVisible(not lst.count())
        self._ptx_sync_none()

    def _refresh_user_material_items(self):
        r = super()._refresh_user_material_items()
        if self._ptx_list is not None:
            self._ptx_fill()
        return r

    def choose_user_material(self, key: str, **k) -> bool:
        ok = super().choose_user_material(key, **k)
        self._ptx_sync_none()
        return ok

    def _ptx_paint(self):
        """What the Paint Bucket holds, to know it again: a picture, a copied map, the name of a preset; None: No
        texture."""
        if getattr(self, "_ig_default", False):
            return None
        if getattr(self, "_paint_projected_active", False):
            return self._copied_texture
        src = getattr(self, "t_source", None)
        return self._ptx_custom() or (src.currentText() if src is not None else None)

    def _ptx_held_row(self) -> int:
        """The texture (of _ptx_entries, then _ptx_own) that the Paint Bucket holds; -1: none of them."""
        key = self._own_picture_held()
        if key in self._ptx_own:
            return len(self._ptx_entries) + self._ptx_own.index(key)
        now = self._ptx_paint()
        if self._ptx_copy is None or now is None:
            return -1
        copy, then = self._ptx_copy
        if now is not then and not (isinstance(now, str) and isinstance(then, str) and now == then):
            return -1
        return next((i for i, (s, _p) in enumerate(self._ptx_entries) if s is copy), -1)

    def _ptx_sync_none(self):
        """The No texture button pressed while it is the paint, the colour painting pressed, and the texture painting
        marked in the list."""
        none = getattr(self, "_ptx_none", None)
        if none is not None:
            none.setChecked(bool(getattr(self, "_ig_default", False)))
        now = self._ptx_colour_now()
        for rgb, b in getattr(self, "_ptx_swatches", ()):
            b.setChecked(rgb == now)
        lst = self._ptx_list
        if lst is not None:
            row = self._ptx_held_row()
            lst.blockSignals(True)
            if row < 0:
                lst.clearSelection()
            lst.setCurrentRow(row)
            lst.blockSignals(False)

    def _ptx_custom(self):
        """The picture (name, image) the Paint Bucket holds, or None: a preset, a map or No texture paints."""
        if getattr(self, "_ig_default", False) or getattr(self, "_paint_projected_active", False):
            return None
        src = getattr(self, "t_source", None)
        return self._custom_texture if src is not None and src.currentIndex() == src.count() - 1 else None

    def _ptx_colour_now(self):
        """The plain colour the Paint Bucket paints with, or None."""
        custom = self._ptx_custom()
        if custom is None:
            return None
        name = str(custom[0])
        if not name.startswith("Colour #") or len(name) != 14:
            return None
        try:
            return tuple(int(name[8 + 2 * k:10 + 2 * k], 16) for k in range(3))
        except ValueError:
            return None

    @staticmethod
    def _ptx_swatch_css(rgb) -> str:
        r, g, b = rgb
        edge = "#8a8a8a" if r + g + b > 600 else "rgba(0,0,0,0.35)"
        return (f"QToolButton {{ background: rgb({r},{g},{b}); border: 1px solid {edge}; border-radius: 3px; }}"
                f"QToolButton:hover {{ border: 2px solid #4a90e2; }}"
                f"QToolButton:checked {{ border: 3px solid #2f7df6; }}")

    def _set_material(self, *a, **k):
        r = super()._set_material(*a, **k)
        self._ptx_sync_none()
        return r

    # ------------------------------------------------------------------ a click paints with it again
    def _ptx_clicked(self, item):
        row = self._ptx_list.row(item)
        if not 0 <= row < len(self._ptx_entries) + len(self._ptx_own):
            return
        self._ptx_use(row)
        self._ptx_sync_none()  # Qt marked it: not if its file is gone

    def use_no_texture(self) -> bool:
        """The Paint Bucket takes paint off: each face clicked next shows the plain building again (Ctrl+click the
        joined faces, Ctrl+Shift the building, Shift the whole model, as any paint)."""
        if getattr(self, "click_mode", None) != "paint" and hasattr(self, "set_mode"):
            self.set_mode("paint")
        if getattr(self, "_sample_pick_mode", False) and hasattr(self, "set_sample_pick_mode"):
            self.set_sample_pick_mode(False, quiet=True)  # the next click takes paint off, it does not copy
        self._paint_projected_active = False
        self._ig_default = True  # IngeTrazo's Default material (ui/inge_paint.py): painting with it takes paint off
        self._ptx_sync_none()
        msg = ("No texture (Default): click a wall or roof to take its paint off, or a 3D model to bring back its own "
               "texture · Ctrl+click joined faces (a whole model) · Ctrl+Shift the building")
        self.statusBar().showMessage(msg)
        note = getattr(self, "mat_note", None)
        if note is not None:
            note.setText("Painting with No texture: faces clicked go back to the plain building, 3D models to their "
                         "own texture.")
        return True

    def use_paint_colour(self, rgb) -> bool:
        """The Paint Bucket paints the plain colour *rgb*: each face clicked next takes it."""
        rgb = tuple(int(v) for v in list(rgb)[:3])
        self._ig_default = False  # not No texture any more
        if getattr(self, "_sample_pick_mode", False) and hasattr(self, "set_sample_pick_mode"):
            self.set_sample_pick_mode(False, quiet=True)  # the next click paints, it does not copy
        self._paint_projected_active = False
        self._set_colour_material(rgb)
        if getattr(self, "click_mode", None) != "paint" and hasattr(self, "set_mode"):
            self.set_mode("paint")
        self._ptx_sync_none()
        self.statusBar().showMessage("Painting with colour #%02x%02x%02x: click faces to paint them" % rgb)
        return True

    def _ptx_more_colours(self):
        now = self._ptx_colour_now() or (200, 200, 200)
        c = QtWidgets.QColorDialog.getColor(QtGui.QColor(*now), self, "Paint colour")
        if c.isValid():
            self.use_paint_colour((c.red(), c.green(), c.blue()))

    def _ptx_own_key(self, row: int):
        """The key of the own picture in *row*; None: a copy is there."""
        i = row - len(self._ptx_entries)
        return self._ptx_own[i] if 0 <= i < len(self._ptx_own) else None

    def _ptx_use(self, row: int) -> bool:
        key = self._ptx_own_key(row)
        if key is not None:
            ok = self.choose_user_material(key)
            if ok:
                self.statusBar().showMessage(f"Painting with {self._custom_texture[0]}: click faces to paint them")
            return ok
        sample, piece = self._ptx_entries[row]
        self._ig_default = False  # not No texture any more
        if getattr(self, "_sample_pick_mode", False) and hasattr(self, "set_sample_pick_mode"):
            self.set_sample_pick_mode(False, quiet=True)  # the next click paints, it does not copy again
        if piece is not None and hasattr(self, "take_map_piece"):
            ok = self.take_map_piece(piece)
        elif sample.is_projected and hasattr(self, "_activate_copied_sample"):
            self._activate_copied_sample(sample, sync_bucket=True)
            self.statusBar().showMessage(f"Painting with {sample.label}: click a wall, a roof or a 3D model to put "
                                         "the map on it")
            ok = True
        else:
            self._paint_projected_active = False
            self._copied_texture = sample
            self._set_material(sample.label, sample.image, tile=sample.tile, fit=bool(sample.fit))
            self._ptx_took()
            self.statusBar().showMessage(f"Painting with {sample.label}: click faces to paint them")
            ok = True
        if ok and getattr(self, "click_mode", None) != "paint" and hasattr(self, "set_mode"):
            self.set_mode("paint")
        return ok

    def _ptx_menu(self, pos):
        lst = self._ptx_list
        item = lst.itemAt(pos)
        if item is None:
            return
        row = lst.row(item)
        menu = QtWidgets.QMenu(lst)
        use = menu.addAction("Paint with it")
        size = menu.addAction("Size…") if self._ptx_own_key(row) is not None else None
        drop = menu.addAction("Remove")
        got = menu.exec(lst.viewport().mapToGlobal(pos))
        if got is use:
            self._ptx_use(row)
        elif got is drop:
            self._ptx_remove(row)
        elif got is not None and got is size:
            self.set_own_picture_size(self._ptx_own_key(row))
        self._ptx_sync_none()  # a right-click marks the picture under the mouse: back to the one that paints

    def _ptx_remove(self, row: int):
        key = self._ptx_own_key(row)
        if key is not None:
            self.remove_user_material(key)
            return
        if 0 <= row < len(self._ptx_entries):
            del self._ptx_entries[row]
            self._ptx_fill()
