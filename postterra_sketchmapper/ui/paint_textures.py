"""The Textures box of the Scene panel (a part of the main window, in ui/more_tools.PARTS): with the Paint Bucket, every
texture copied (a piece of the map, a whole map photo, a face's own texture) shows here as a picture, as SketchUp's
Materials tray shows the model's materials. A click on a picture paints with it again; right-click › Remove drops it.
The first picture is always No texture: faces clicked with it lose their paint and show the plain building again
(IngeTrazo's Default material, ui/inge_paint.py).

It sits under the Scene list and shows only while the Paint Bucket is the tool (the owner's sketch of 18 December).
Our own code."""
from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

MAX_TEXTURES = 24  # the oldest copy goes past this many
THUMB = 56  # pixels a side for each picture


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


class PaintTexturesPart:
    _ptx_box = None  # the Textures box (QGroupBox) in the Scene panel
    _ptx_list = None  # its QListWidget of pictures

    def _install_paint_textures(self) -> tuple:
        self._ptx_entries = []  # [(sample, map piece or None)], newest first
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
        note = QtWidgets.QLabel("Copy a map or a face with the Paint Bucket: it shows here. Click one to paint with it.")
        note.setWordWrap(True)
        note.setProperty("muted", True)
        v.addWidget(lst)
        v.addWidget(note)
        box.setSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Maximum)  # the Scene list keeps the room
        self._ptx_note = note
        idx = lay.indexOf(tree)
        lay.insertWidget(idx + 1 if idx >= 0 else lay.count(), box)
        if idx >= 0:
            lay.setStretchFactor(tree, 1)
        box.setVisible(False)
        self._ptx_box, self._ptx_list = box, lst
        self._ptx_fill()  # No texture is there from the start
        return [], {}

    # ------------------------------------------------------------------ shown with the Paint Bucket
    def _sticker_mode_changed(self, mode):
        super()._sticker_mode_changed(mode)
        self._ptx_show(mode == "paint")

    def _ptx_show(self, on: bool):
        box = self._ptx_box
        if box is not None and box.isHidden() == bool(on):  # isHidden: its own flag (isVisible needs the window shown)
            box.setVisible(bool(on))

    # ------------------------------------------------------------------ each copy is kept
    def _sync_copied_texture_ui(self) -> None:
        super()._sync_copied_texture_ui()
        sample = getattr(self, "_copied_texture", None)
        if sample is None or getattr(sample, "image", None) is None or self._ptx_list is None:
            return
        piece = getattr(self, "_map_piece", None)
        if piece is not None and getattr(piece, "name", None) != getattr(sample, "label", None):
            piece = None  # the piece held is not this copy
        entries = self._ptx_entries
        for i, (s, p) in enumerate(entries):
            if s is sample or (p is not None and p is piece):
                if i:  # already there: it comes first again
                    entries.insert(0, entries.pop(i))
                    self._ptx_fill()
                self._ptx_mark(0)
                return
        entries.insert(0, (sample, piece))
        del entries[MAX_TEXTURES:]
        self._ptx_fill()
        self._ptx_mark(0)

    def _ptx_fill(self):
        from .mappaint import _rgb_swatch_pixmap

        lst = self._ptx_list
        lst.blockSignals(True)
        lst.clear()
        none = QtWidgets.QListWidgetItem(QtGui.QIcon(_no_texture_pixmap(THUMB)), "")
        none.setToolTip("No texture · click, then click faces or 3D models to take their paint off (back to plain) · "
                        "Ctrl / Shift for more faces")
        lst.addItem(none)
        for sample, piece in self._ptx_entries:
            try:
                icon = QtGui.QIcon(_rgb_swatch_pixmap(sample.preview_image(THUMB), THUMB))
            except Exception:  # a picture that cannot be shown: its name still is
                icon = QtGui.QIcon()
            it = QtWidgets.QListWidgetItem(icon, "")
            what = "map piece" if piece is not None else ("map photo" if sample.is_projected else "texture")
            it.setToolTip(f"{sample.label} ({what}) · click to paint with it · right-click to remove")
            lst.addItem(it)
        lst.blockSignals(False)
        self._ptx_note.setVisible(not self._ptx_entries)

    def _ptx_mark(self, row: int):
        """Mark texture *row* (of _ptx_entries; -1: No texture) as the one painting."""
        lst = self._ptx_list
        lst.blockSignals(True)
        lst.setCurrentRow(row + 1)
        lst.blockSignals(False)

    # ------------------------------------------------------------------ a click paints with it again
    def _ptx_clicked(self, item):
        row = self._ptx_list.row(item) - 1  # the first picture is No texture
        if row == -1:
            self.use_no_texture()
            return
        if not 0 <= row < len(self._ptx_entries):
            return
        self._ptx_use(row)

    def use_no_texture(self) -> bool:
        """The Paint Bucket takes paint off: each face clicked next shows the plain building again (Ctrl+click the
        joined faces, Ctrl+Shift the building, Shift the whole model, as any paint)."""
        if getattr(self, "click_mode", None) != "paint" and hasattr(self, "set_mode"):
            self.set_mode("paint")
        if getattr(self, "_sample_pick_mode", False) and hasattr(self, "set_sample_pick_mode"):
            self.set_sample_pick_mode(False, quiet=True)  # the next click takes paint off, it does not copy
        self._paint_projected_active = False
        self._ig_default = True  # IngeTrazo's Default material (ui/inge_paint.py): painting with it takes paint off
        if self._ptx_list is not None:
            self._ptx_mark(-1)
        msg = ("No texture: click a wall, a roof or a 3D model to take its paint off · Ctrl+click joined faces (a "
               "whole model) · Ctrl+Shift the building")
        self.statusBar().showMessage(msg)
        note = getattr(self, "mat_note", None)
        if note is not None:
            note.setText("Painting with No texture: faces clicked go back to the plain building.")
        return True

    def _ptx_use(self, row: int) -> bool:
        sample, piece = self._ptx_entries[row]
        self._ig_default = False  # not No texture any more
        if getattr(self, "_sample_pick_mode", False) and hasattr(self, "set_sample_pick_mode"):
            self.set_sample_pick_mode(False, quiet=True)  # the next click paints, it does not copy again
        if piece is not None and hasattr(self, "take_map_piece"):
            ok = self.take_map_piece(piece)
        elif sample.is_projected and hasattr(self, "_activate_copied_sample"):
            self._activate_copied_sample(sample, sync_bucket=True)
            self.statusBar().showMessage(f"Painting with {sample.label}: click a roof or a 3D model to put the map "
                                         "on it")
            ok = True
        else:
            self._paint_projected_active = False
            self._copied_texture = sample
            self._set_material(sample.label, sample.image, tile=sample.tile, fit=bool(sample.fit))
            self._sync_copied_texture_ui()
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
        row = lst.row(item) - 1
        if row < 0:
            return  # No texture is always there
        menu = QtWidgets.QMenu(lst)
        use = menu.addAction("Paint with it")
        drop = menu.addAction("Remove")
        got = menu.exec(lst.viewport().mapToGlobal(pos))
        if got is use:
            self._ptx_use(row)
        elif got is drop:
            self._ptx_remove(row)

    def _ptx_remove(self, row: int):
        if 0 <= row < len(self._ptx_entries):
            del self._ptx_entries[row]
            self._ptx_fill()
