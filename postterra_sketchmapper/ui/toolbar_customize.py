"""Customize toolbar icon pixel sizes (12 px - 36 px) and user-arrangeable / show-hideable tool & panel icons.

Provides:
- ``ToolbarCustomizeDialog``: live-preview dialog for resizing icons in pixels and arranging / showing / hiding
  icons on the Drawing Tools rail (``self.rail``) and the Panel Icons rail (``self.tray_rail``).
- ``ToolbarCustomizeTools``: mixin for ``MainWindow`` (zero method collisions with existing window parts).
"""
from __future__ import annotations

import shiboken6
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from . import store
from . import theme as th


ICON_PX_PRESETS = (14, 16, 20, 24, 32)

# Optional SketchUp & camera tools available to add onto the Drawing Tools rail (unchecked by default).
EXTRA_RAIL_TOOLS = (
    "followme",
    "rrect",
    "dimension",
    "freehand",
    "arc_center",
    "arc3",
    "pie",
    "text3d",
    "lasso",
    "tagtool",
    "orbit",
    "pan",
    "zoom",
    "zoomwin",
)

# Fallback Tabler/SketchUp SVG icon names for optional & special actions.
EXTRA_TOOL_ICONS = {
    "followme": "su-follow-me",
    "rrect": "su-rect-rotated",
    "dimension": "su-dimension",
    "freehand": "su-freehand",
    "arc_center": "su-arc",
    "arc3": "su-arc-3pt",
    "pie": "su-pie",
    "text3d": "su-text-3d",
    "lasso": "su-lasso",
    "tagtool": "tag",
    "orbit": "rotate-360",
    "pan": "su-pan",
    "zoom": "su-zoom",
    "zoomwin": "su-zoom-window",
    "ngon": "polygon",
    "arc2": "su-arc-2pt",
    "flip": "su-flip",
    "shapes": "shapes",
    "position_texture": "pin-texture",
    "import_image_face": "image-face",
    "floorplan_pic": "floorplan",
    "scene": "list-tree",
}

_SPECIAL_RAIL_ATTRS = (
    ("shapes", "shapes_act"),
    ("position_texture", "position_texture_act"),
    ("import_image_face", "import_image_face_act"),
    ("floorplan_pic", "floorplan_pic_act"),
)

_ITEM_FLAGS = (
    Qt.ItemIsEnabled
    | Qt.ItemIsSelectable
    | Qt.ItemIsUserCheckable
    | Qt.ItemIsDragEnabled
)


def _dedup_str(items) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for item in items or ():
        s = str(item or "").strip()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out


def _shortcut_text(act: QtGui.QAction) -> str:
    seq = act.shortcut()
    if seq and not seq.isEmpty():
        return seq.toString(QtGui.QKeySequence.NativeText)
    return ""


class ToolbarCustomizeDialog(QtWidgets.QDialog):
    """Live-preview dialog for adjusting icon size (px) and arranging / showing / hiding toolbar icons."""

    def __init__(self, host, initial_tab: str = "rail", parent: QtWidgets.QWidget | None = None):
        super().__init__(parent if parent is not None else (host if isinstance(host, QtWidgets.QWidget) else None))
        self.setObjectName("ToolbarCustomizeDialog")
        self.setWindowTitle("Customize Icons & Size")
        self.setMinimumSize(540, 560)
        self.resize(600, 620)

        self._host = host
        self._updating = False
        self._committed = False
        self._px_touched = False

        # Snapshot initial state for Cancel rollback
        self._initial_icon_px = store.icon_px()
        self._initial_preset = store.ui_layout()["icons"]
        self._initial_effective_px = host.rail.icon_px() if getattr(host, "rail", None) is not None else store.ICON_PX_DEFAULT
        self._initial_rail_cfg = store.toolbar_config("rail")
        self._initial_tray_cfg = store.toolbar_config("tray")
        self._initial_rail_state = host._tbc_current_state("rail")
        self._initial_tray_state = host._tbc_current_state("tray")

        self._tab_lists: dict[str, QtWidgets.QListWidget] = {}
        self._tab_searches: dict[str, QtWidgets.QLineEdit] = {}
        self._tab_counts: dict[str, QtWidgets.QLabel] = {}
        self._tab_touched: set[str] = set()

        self._build_ui()
        self.refresh_from_host()
        self.select_tab(initial_tab)

    # ------------------------------------------------------------------ UI construction
    def _build_ui(self) -> None:
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(10)

        # ---- Top Section: Icon Size (px)
        size_box = QtWidgets.QGroupBox("Icon size (px)")
        size_box.setObjectName("CustomizeIconSizeGroup")
        size_lay = QtWidgets.QVBoxLayout(size_box)
        size_lay.setContentsMargins(12, 10, 12, 10)
        size_lay.setSpacing(8)

        ctrl_row = QtWidgets.QHBoxLayout()
        ctrl_row.setSpacing(8)

        self.icon_px_slider = QtWidgets.QSlider(Qt.Horizontal)
        self.icon_px_slider.setObjectName("icon_px_slider")
        self.icon_px_slider.setRange(store.ICON_PX_MIN, store.ICON_PX_MAX)
        self.icon_px_slider.setSingleStep(1)
        self.icon_px_slider.setPageStep(4)
        self.icon_px_slider.setTickPosition(QtWidgets.QSlider.TicksBelow)
        self.icon_px_slider.setTickInterval(4)
        self.icon_px_slider.setToolTip("Drag to resize toolbar icons live (12 px to 36 px)")

        self.icon_px_spin = QtWidgets.QSpinBox()
        self.icon_px_spin.setObjectName("icon_px_spin")
        self.icon_px_spin.setRange(store.ICON_PX_MIN, store.ICON_PX_MAX)
        self.icon_px_spin.setSuffix(" px")
        self.icon_px_spin.setFixedWidth(84)
        self.icon_px_spin.setToolTip("Exact icon size in pixels (12 px to 36 px)")

        ctrl_row.addWidget(QtWidgets.QLabel(f"{store.ICON_PX_MIN} px"))
        ctrl_row.addWidget(self.icon_px_slider, 1)
        ctrl_row.addWidget(QtWidgets.QLabel(f"{store.ICON_PX_MAX} px"))
        ctrl_row.addWidget(self.icon_px_spin)
        size_lay.addLayout(ctrl_row)

        preset_row = QtWidgets.QHBoxLayout()
        preset_row.setSpacing(6)
        quick_lbl = QtWidgets.QLabel("Quick sizes:")
        quick_lbl.setProperty("muted", True)
        preset_row.addWidget(quick_lbl)
        self.preset_buttons: dict[int, QtWidgets.QPushButton] = {}
        for px in ICON_PX_PRESETS:
            btn = QtWidgets.QPushButton(f"{px} px")
            btn.setObjectName(f"icon_px_preset_{px}")
            btn.setCursor(Qt.PointingHandCursor)
            btn.setCheckable(True)
            btn.setToolTip(f"Set icon size to {px} px")
            btn.clicked.connect(lambda _checked=False, v=px: self._on_preset_clicked(v))
            preset_row.addWidget(btn)
            self.preset_buttons[px] = btn
        preset_row.addStretch(1)
        size_lay.addLayout(preset_row)

        root.addWidget(size_box)

        # ---- Center Section: Tabs for Drawing Tools & Panel Icons
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.setObjectName("ToolbarCustomizeTabs")
        rail_page = self._build_tab_page("rail", "Drag rows or use the buttons to arrange tools. Check to show, uncheck to hide.")
        tray_page = self._build_tab_page("tray", "Drag rows or use the buttons to arrange panel icons. Check to show, uncheck to hide.")
        self.tabs.addTab(rail_page, "Drawing Tools")
        self.tabs.addTab(tray_page, "Panel Icons")
        root.addWidget(self.tabs, 1)

        # Expose convenient list / search attributes
        self.rail_list = self._tab_lists["rail"]
        self.tray_list = self._tab_lists["tray"]
        self.rail_search = self._tab_searches["rail"]
        self.tray_search = self._tab_searches["tray"]

        # ---- Bottom Row: Reset All / Cancel / OK
        bottom = QtWidgets.QHBoxLayout()
        bottom.setSpacing(8)
        self.reset_all_btn = QtWidgets.QPushButton("Reset All to Default")
        self.reset_all_btn.setObjectName("tbc_reset_all_btn")
        self.reset_all_btn.setToolTip("Restore default icon size (16 px) and default tool & panel icon order")
        self.reset_all_btn.clicked.connect(self._on_reset_all)
        bottom.addWidget(self.reset_all_btn)
        bottom.addStretch(1)

        self.cancel_btn = QtWidgets.QPushButton("Cancel")
        self.cancel_btn.setObjectName("tbc_cancel_btn")
        self.cancel_btn.clicked.connect(self.reject)
        bottom.addWidget(self.cancel_btn)

        self.ok_btn = QtWidgets.QPushButton("OK")
        self.ok_btn.setObjectName("tbc_ok_btn")
        self.ok_btn.setDefault(True)
        self.ok_btn.clicked.connect(self.accept)
        bottom.addWidget(self.ok_btn)
        root.addLayout(bottom)

        # Wire icon size slider <-> spin
        self.icon_px_slider.valueChanged.connect(self._on_slider_changed)
        self.icon_px_spin.valueChanged.connect(self._on_spin_changed)

    def _build_tab_page(self, which: str, hint_text: str) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(page)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(8)

        hint = QtWidgets.QLabel(hint_text)
        hint.setWordWrap(True)
        hint.setProperty("muted", True)
        lay.addWidget(hint)

        search_row = QtWidgets.QHBoxLayout()
        search_row.setSpacing(6)
        search = QtWidgets.QLineEdit()
        search.setObjectName(f"{which}_search")
        search.setPlaceholderText("Filter icons by name or shortcut…")
        search.setClearButtonEnabled(True)
        search.textChanged.connect(lambda text, w=which: self._filter_list(w, text))
        search_row.addWidget(search, 1)

        count_lbl = QtWidgets.QLabel("")
        count_lbl.setProperty("muted", True)
        search_row.addWidget(count_lbl)
        lay.addLayout(search_row)

        body = QtWidgets.QHBoxLayout()
        body.setSpacing(10)

        lw = QtWidgets.QListWidget()
        lw.setObjectName(f"{which}_list")
        lw.setDragEnabled(True)
        lw.setAcceptDrops(True)
        lw.setDropIndicatorShown(True)
        lw.setDragDropMode(QtWidgets.QAbstractItemView.InternalMove)
        lw.setDefaultDropAction(Qt.MoveAction)
        lw.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        lw.setIconSize(QtCore.QSize(20, 20))
        lw.setSpacing(2)
        lw.setUniformItemSizes(True)
        lw.itemChanged.connect(lambda item, w=which: self._on_item_changed(w, item))
        lw.model().rowsMoved.connect(lambda *_, w=which: self._on_rows_moved(w))
        body.addWidget(lw, 1)

        side = QtWidgets.QVBoxLayout()
        side.setSpacing(6)

        pin_btn = QtWidgets.QPushButton("Pin to Top")
        pin_btn.setObjectName(f"{which}_pin_btn")
        pin_btn.setToolTip("Move the selected icon to the very top of the bar")
        pin_btn.clicked.connect(lambda _=False, w=which: self._pin_selected(w))

        up_btn = QtWidgets.QPushButton("▲ Move Up")
        up_btn.setObjectName(f"{which}_up_btn")
        up_btn.setToolTip("Move the selected icon up one position")
        up_btn.clicked.connect(lambda _=False, w=which: self._move_selected(w, -1))

        down_btn = QtWidgets.QPushButton("▼ Move Down")
        down_btn.setObjectName(f"{which}_down_btn")
        down_btn.setToolTip("Move the selected icon down one position")
        down_btn.clicked.connect(lambda _=False, w=which: self._move_selected(w, 1))

        show_all_btn = QtWidgets.QPushButton("Show All")
        show_all_btn.setObjectName(f"{which}_show_all_btn")
        show_all_btn.setToolTip("Show every icon in this list on the bar")
        show_all_btn.clicked.connect(lambda _=False, w=which: self._show_all(w))

        reset_btn = QtWidgets.QPushButton("Reset Default")
        reset_btn.setObjectName(f"{which}_reset_btn")
        reset_btn.setToolTip("Restore default order and visibility for this bar")
        reset_btn.clicked.connect(lambda _=False, w=which: self._reset_tab(w))

        for btn in (pin_btn, up_btn, down_btn):
            side.addWidget(btn)
        side.addSpacing(8)
        for btn in (show_all_btn, reset_btn):
            side.addWidget(btn)
        side.addStretch(1)
        body.addLayout(side)

        lay.addLayout(body, 1)

        self._tab_lists[which] = lw
        self._tab_searches[which] = search
        self._tab_counts[which] = count_lbl
        setattr(self, f"{which}_pin_btn", pin_btn)
        setattr(self, f"{which}_up_btn", up_btn)
        setattr(self, f"{which}_down_btn", down_btn)
        setattr(self, f"{which}_show_all_btn", show_all_btn)
        setattr(self, f"{which}_reset_btn", reset_btn)
        return page

    # ------------------------------------------------------------------ Population & syncing
    def select_tab(self, which: str) -> None:
        self.tabs.setCurrentIndex(1 if which == "tray" else 0)

    def refresh_from_host(self) -> None:
        """Reload slider/spin and both icon lists from the host window's live state."""
        self._updating = True
        try:
            px = self._host.rail.icon_px() if getattr(self._host, "rail", None) is not None else store.ICON_PX_DEFAULT
            px = max(store.ICON_PX_MIN, min(store.ICON_PX_MAX, int(px)))
            self.icon_px_slider.setValue(px)
            self.icon_px_spin.setValue(px)
            self._sync_preset_checks(px)
            self._populate_list("rail")
            self._populate_list("tray")
        finally:
            self._updating = False

    def sync_icon_px(self, px: int) -> None:
        """Update the pixel size controls without triggering another host update."""
        px = max(store.ICON_PX_MIN, min(store.ICON_PX_MAX, int(px)))
        prev = self._updating
        self._updating = True
        try:
            self.icon_px_slider.setValue(px)
            self.icon_px_spin.setValue(px)
            self._sync_preset_checks(px)
        finally:
            self._updating = prev

    def _sync_preset_checks(self, px: int) -> None:
        for val, btn in self.preset_buttons.items():
            btn.setChecked(val == px)

    def _populate_list(self, which: str) -> None:
        lw = self._tab_lists[which]
        query = self._tab_searches[which].text()
        catalog = self._host._tbc_rail_catalog() if which == "rail" else self._host._tbc_tray_catalog()
        pal = th.palette(getattr(self._host, "theme_name", "light"))
        fg = pal["text"]

        lw.clear()
        for entry in catalog:
            label = entry["label"]
            shortcut = entry.get("shortcut", "")
            text = f"{label}  ({shortcut})" if shortcut else label
            item = QtWidgets.QListWidgetItem(text)
            item.setFlags(_ITEM_FLAGS)
            item.setCheckState(Qt.Checked if entry["visible"] else Qt.Unchecked)
            item.setData(Qt.UserRole, entry["key"])
            search_blob = f"{label} {shortcut} {entry['key']} {entry.get('tooltip', '')}".lower()
            item.setData(Qt.UserRole + 1, search_blob)
            if entry.get("tooltip"):
                item.setToolTip(entry["tooltip"])
            icon_name = entry.get("icon", "")
            ico = th.icon(icon_name, fg, 20) if icon_name else QtGui.QIcon()
            if ico.isNull() and entry.get("action") is not None:
                ico = entry["action"].icon()
            if not ico.isNull():
                item.setIcon(ico)
            lw.addItem(item)
        if lw.count():
            lw.setCurrentRow(0)
        self._filter_list(which, query)
        self._update_count_label(which)

    def _update_count_label(self, which: str) -> None:
        lw = self._tab_lists[which]
        shown = sum(1 for i in range(lw.count()) if lw.item(i).checkState() == Qt.Checked)
        self._tab_counts[which].setText(f"{shown}/{lw.count()} shown")

    def _filter_list(self, which: str, query: str) -> None:
        lw = self._tab_lists[which]
        needle = (query or "").strip().lower()
        for i in range(lw.count()):
            item = lw.item(i)
            blob = str(item.data(Qt.UserRole + 1) or item.text().lower())
            item.setHidden(bool(needle) and needle not in blob)

    def _collect_tab_state(self, which: str) -> tuple[list[str], list[str]]:
        lw = self._tab_lists[which]
        order: list[str] = []
        hidden: list[str] = []
        for i in range(lw.count()):
            item = lw.item(i)
            key = str(item.data(Qt.UserRole) or "")
            if not key:
                continue
            order.append(key)
            if item.checkState() != Qt.Checked:
                hidden.append(key)
        return order, hidden

    # ------------------------------------------------------------------ Live interaction handlers
    def _on_slider_changed(self, value: int) -> None:
        if self._updating:
            return
        self._updating = True
        try:
            self.icon_px_spin.setValue(value)
            self._sync_preset_checks(value)
        finally:
            self._updating = False
        self._px_touched = True
        self._host.set_rail_icon_px(value, persist=False)

    def _on_spin_changed(self, value: int) -> None:
        if self._updating:
            return
        self._updating = True
        try:
            self.icon_px_slider.setValue(value)
            self._sync_preset_checks(value)
        finally:
            self._updating = False
        self._px_touched = True
        self._host.set_rail_icon_px(value, persist=False)

    def _on_preset_clicked(self, px: int) -> None:
        self._px_touched = True
        if self.icon_px_spin.value() == px:
            self._sync_preset_checks(px)
            self._host.set_rail_icon_px(px, persist=False)
        else:
            self.icon_px_spin.setValue(px)

    def _on_item_changed(self, which: str, item: QtWidgets.QListWidgetItem) -> None:
        if self._updating:
            return
        lw = self._tab_lists[which]
        # Never allow all icons on a bar to be hidden
        checked = sum(1 for i in range(lw.count()) if lw.item(i).checkState() == Qt.Checked)
        if checked == 0 and item is not None:
            self._updating = True
            try:
                item.setCheckState(Qt.Checked)
            finally:
                self._updating = False
            return
        self._apply_tab_live(which)

    def _on_rows_moved(self, which: str) -> None:
        if self._updating:
            return
        self._apply_tab_live(which)

    def _apply_tab_live(self, which: str) -> None:
        self._tab_touched.add(which)
        order, hidden = self._collect_tab_state(which)
        self._host.apply_toolbar_customization(which, order, hidden, persist=False)
        self._update_count_label(which)

    def _pin_selected(self, which: str) -> None:
        lw = self._tab_lists[which]
        row = lw.currentRow()
        if row <= 0 or row >= lw.count():
            return
        self._updating = True
        try:
            item = lw.takeItem(row)
            lw.insertItem(0, item)
            lw.setCurrentRow(0)
            lw.scrollToItem(item)
        finally:
            self._updating = False
        self._apply_tab_live(which)

    def _move_selected(self, which: str, delta: int) -> None:
        lw = self._tab_lists[which]
        row = lw.currentRow()
        if row < 0 or row >= lw.count():
            return
        # Step to the next/previous visible row when a search filter is active
        target = row + delta
        while 0 <= target < lw.count() and lw.item(target).isHidden():
            target += delta
        if not (0 <= target < lw.count()):
            return
        self._updating = True
        try:
            item = lw.takeItem(row)
            lw.insertItem(target, item)
            lw.setCurrentRow(target)
            lw.scrollToItem(item)
        finally:
            self._updating = False
        self._apply_tab_live(which)

    def _show_all(self, which: str) -> None:
        lw = self._tab_lists[which]
        self._updating = True
        try:
            for i in range(lw.count()):
                lw.item(i).setCheckState(Qt.Checked)
        finally:
            self._updating = False
        self._apply_tab_live(which)

    def _reset_tab(self, which: str) -> None:
        self._tab_touched.add(which)
        self._host._tbc_apply_stock_bar(which)
        self._updating = True
        try:
            self._populate_list(which)
        finally:
            self._updating = False

    def _on_reset_all(self) -> None:
        self._px_touched = True
        self._tab_touched.update(("rail", "tray"))
        self._host._tbc_apply_stock_bar("rail")
        self._host._tbc_apply_stock_bar("tray")
        self._host.set_rail_icon_px(store.ICON_PX_DEFAULT, persist=False)
        self._updating = True
        try:
            self.icon_px_slider.setValue(store.ICON_PX_DEFAULT)
            self.icon_px_spin.setValue(store.ICON_PX_DEFAULT)
            self._sync_preset_checks(store.ICON_PX_DEFAULT)
            self._populate_list("rail")
            self._populate_list("tray")
        finally:
            self._updating = False

    # ------------------------------------------------------------------ Commit / Rollback
    def accept(self) -> None:
        self._committed = True
        if self._px_touched:
            px = self.icon_px_spin.value()
            if (
                px == store.ICON_PX_DEFAULT
                and self._initial_icon_px == 0
                and self._initial_preset == "normal"
            ):
                self._host.set_rail_icon_px(None, persist=True)
            else:
                self._host.set_rail_icon_px(px, persist=True)
        for which in ("rail", "tray"):
            if which in self._tab_touched:
                order, hidden = self._collect_tab_state(which)
                self._host.apply_toolbar_customization(which, order, hidden, persist=True)
        super().accept()

    def reject(self) -> None:
        if not self._committed:
            self._revert_snapshot()
        super().reject()

    def _revert_snapshot(self) -> None:
        # Restore rail & tray to initial live state without mutating store
        for which, init_state in (
            ("rail", self._initial_rail_state),
            ("tray", self._initial_tray_state),
        ):
            if which not in self._tab_touched:
                continue
            order, hidden = init_state
            if self._host._tbc_is_stock_state(which, order, hidden):
                self._host._tbc_apply_stock_bar(which)
            else:
                self._host.apply_toolbar_customization(which, order, hidden, persist=False)

        # Restore icon size if modified during this session
        if self._px_touched:
            if self._initial_icon_px > 0:
                self._host.set_rail_icon_px(self._initial_icon_px, persist=False)
            else:
                for rail in self._host._tbc_all_rails():
                    rail.set_icon_size(self._initial_preset)
                if self._host.rail.icon_px() != self._initial_effective_px:
                    self._host.set_rail_icon_px(self._initial_effective_px, persist=False)
                else:
                    self._host._tbc_refresh_rails_layout()


class ToolbarCustomizeTools:
    """Mixed into MainWindow: live icon pixel sizing and user-arrangeable / show-hideable rail & tray icons."""

    def _init_toolbar_customizer(self) -> None:
        """Capture stock rail & tray catalogs and apply any saved user customization.

        Default invariant: if no custom toolbar config and no custom icon_px are saved in ``store``,
        neither ``self.rail`` nor ``self.tray_rail`` is mutated at startup.
        """
        self._tbc_dialog: ToolbarCustomizeDialog | None = None
        self._tbc_rail_actions: dict[str, QtGui.QAction] = {}
        self._tbc_tray_actions: dict[str, QtGui.QAction] = {}
        self._tbc_stock_rail_entries: list[str | None] = []
        self._tbc_stock_rail_keys: list[str] = []
        self._tbc_extra_rail_keys: list[str] = []
        self._tbc_stock_tray_entries: list[str | None] = []
        self._tbc_stock_tray_keys: list[str] = []
        self._tbc_state: dict[str, tuple[list[str], list[str]]] = {}

        # Map existing QAction instances on self.rail -> stable string keys
        act_to_key: dict[int, str] = {}
        for mode, act in getattr(self, "tool_actions", {}).items():
            if act is not None:
                act_to_key[id(act)] = mode
        for key, attr in _SPECIAL_RAIL_ATTRS:
            act = getattr(self, attr, None)
            if act is not None:
                act_to_key[id(act)] = key

        rail = getattr(self, "rail", None)
        if rail is not None:
            for g_idx, group in enumerate(getattr(rail, "_groups", ())):
                if g_idx:
                    self._tbc_stock_rail_entries.append(None)
                for btn in group:
                    act = btn.defaultAction()
                    if act is None:
                        continue
                    key = act_to_key.get(id(act))
                    if not key:
                        key = f"custom_{len(self._tbc_stock_rail_keys)}"
                    self._tbc_rail_actions[key] = act
                    self._tbc_stock_rail_entries.append(key)
                    if key not in self._tbc_stock_rail_keys:
                        self._tbc_stock_rail_keys.append(key)

        # Register optional extra SketchUp / camera tools (hidden by default on the Drawing Tools rail)
        stock_rail_set = set(self._tbc_stock_rail_keys)
        for key in EXTRA_RAIL_TOOLS:
            if key in stock_rail_set:
                continue
            act = getattr(self, "tool_actions", {}).get(key)
            if act is None and key == "text3d":
                act = getattr(self, "text3d_act", None)
            if act is None:
                continue
            if not act.property("tablerIcon") and key in EXTRA_TOOL_ICONS:
                act.setProperty("tablerIcon", EXTRA_TOOL_ICONS[key])
            self._tbc_rail_actions[key] = act
            self._tbc_extra_rail_keys.append(key)

        # Map existing QAction instances on self.tray_rail -> stable string keys
        tray_act_to_key: dict[int, str] = {}
        scene_act = getattr(self, "scene_act", None)
        if scene_act is not None:
            tray_act_to_key[id(scene_act)] = "scene"
        for key, act in getattr(self, "tray_actions", {}).items():
            if act is not None:
                tray_act_to_key[id(act)] = key

        tray_rail = getattr(self, "tray_rail", None)
        if tray_rail is not None:
            for g_idx, group in enumerate(getattr(tray_rail, "_groups", ())):
                if g_idx:
                    self._tbc_stock_tray_entries.append(None)
                for btn in group:
                    act = btn.defaultAction()
                    if act is None:
                        continue
                    key = tray_act_to_key.get(id(act))
                    if not key:
                        key = f"tray_{len(self._tbc_stock_tray_keys)}"
                    self._tbc_tray_actions[key] = act
                    self._tbc_stock_tray_entries.append(key)
                    if key not in self._tbc_stock_tray_keys:
                        self._tbc_stock_tray_keys.append(key)

        self._tbc_state["rail"] = (
            list(self._tbc_stock_rail_keys) + list(self._tbc_extra_rail_keys),
            list(self._tbc_extra_rail_keys),
        )
        self._tbc_state["tray"] = (list(self._tbc_stock_tray_keys), [])
        self._tbc_initialized = True

        # Apply saved customizations ONLY when explicitly present (preserve byte-for-byte stock startup otherwise)
        rail_cfg = store.toolbar_config("rail")
        if rail_cfg["order"] or rail_cfg["hidden"]:
            self.apply_toolbar_customization("rail", rail_cfg["order"], rail_cfg["hidden"], persist=False)

        tray_cfg = store.toolbar_config("tray")
        if tray_cfg["order"] or tray_cfg["hidden"]:
            self.apply_toolbar_customization("tray", tray_cfg["order"], tray_cfg["hidden"], persist=False)

        saved_px = store.icon_px()
        if saved_px > 0:
            self.set_rail_icon_px(saved_px, persist=False)

    def _tbc_ensure_init(self) -> None:
        if not getattr(self, "_tbc_initialized", False):
            self._init_toolbar_customizer()

    def _tbc_all_rails(self) -> list:
        return [
            r
            for r in (
                getattr(self, "rail", None),
                getattr(self, "tray_rail", None),
                getattr(self, "lts_rail", None),
            )
            if r is not None
        ]

    def _tbc_icon_for_action(self, key: str, act: QtGui.QAction) -> str:
        name = str(act.property("tablerIcon") or "").strip()
        if name:
            return name
        fallback = EXTRA_TOOL_ICONS.get(key) or th.TOOL_ICONS.get(key, "")
        if fallback:
            act.setProperty("tablerIcon", fallback)
        return fallback

    def _tbc_stock_state(self, which: str) -> tuple[list[str], list[str]]:
        self._tbc_ensure_init()
        if which == "rail":
            return (
                list(self._tbc_stock_rail_keys) + list(self._tbc_extra_rail_keys),
                list(self._tbc_extra_rail_keys),
            )
        return (list(self._tbc_stock_tray_keys), [])

    def _tbc_current_state(self, which: str) -> tuple[list[str], list[str]]:
        self._tbc_ensure_init()
        order, hidden = self._tbc_state.get(which, self._tbc_stock_state(which))
        return list(order), list(hidden)

    def _tbc_is_stock_state(self, which: str, order: list[str], hidden: list[str]) -> bool:
        stock_order, stock_hidden = self._tbc_stock_state(which)
        return list(order) == stock_order and set(hidden) == set(stock_hidden)

    def _tbc_catalog_for(self, which: str) -> list[dict]:
        self._tbc_ensure_init()
        order, hidden = self._tbc_current_state(which)
        hidden_set = set(hidden)
        actions = self._tbc_rail_actions if which == "rail" else self._tbc_tray_actions
        stock_visible = set(self._tbc_stock_rail_keys if which == "rail" else self._tbc_stock_tray_keys)
        catalog: list[dict] = []
        for key in order:
            act = actions.get(key)
            if act is None:
                continue
            label = act.text().replace("&", "").strip() or key
            catalog.append(
                {
                    "key": key,
                    "label": label,
                    "shortcut": _shortcut_text(act),
                    "icon": self._tbc_icon_for_action(key, act),
                    "tooltip": act.toolTip() or label,
                    "default_visible": key in stock_visible,
                    "visible": key not in hidden_set,
                    "action": act,
                }
            )
        return catalog

    def _tbc_rail_catalog(self) -> list[dict]:
        """Introspectable catalog of Drawing Tools icons in their current order."""
        return self._tbc_catalog_for("rail")

    def _tbc_tray_catalog(self) -> list[dict]:
        """Introspectable catalog of Panel Icons in their current order."""
        return self._tbc_catalog_for("tray")

    def _tbc_refresh_rails_layout(self) -> None:
        for bar in (
            getattr(self, "rail_bar", None),
            getattr(self, "tray_bar", None),
            getattr(self, "lts_bar", None),
        ):
            if bar is not None:
                bar.adjustSize()
                bar.updateGeometry()
        if hasattr(self, "_balance_edges"):
            self._balance_edges()
        if hasattr(self, "_queue_place_panels"):
            self._queue_place_panels()

    def _tbc_apply_stock_bar(self, which: str) -> None:
        self._tbc_ensure_init()
        if which == "rail":
            target = getattr(self, "rail", None)
            entries = self._tbc_stock_rail_entries
            actions_map = self._tbc_rail_actions
        elif which == "tray":
            target = getattr(self, "tray_rail", None)
            entries = self._tbc_stock_tray_entries
            actions_map = self._tbc_tray_actions
        else:
            return
        if target is None:
            return
        seq = [None if item is None else actions_map[item] for item in entries if item is None or item in actions_map]
        target.set_actions(seq)
        pal = th.palette(getattr(self, "theme_name", "light"))
        target.retint(pal["text"], pal["accent_text"])
        self._tbc_state[which] = self._tbc_stock_state(which)
        self._tbc_refresh_rails_layout()

    # ------------------------------------------------------------------ Public MainWindow API
    def set_rail_icon_px(self, px: int | None, *, persist: bool = True) -> None:
        """Apply a custom icon pixel size (12..36) live to rail, tray_rail, and lts_rail."""
        self._tbc_ensure_init()
        rails = self._tbc_all_rails()
        if px is None or int(px) <= 0:
            if persist:
                store.set_icon_px(None)
            preset = store.ui_layout()["icons"]
            for rail in rails:
                rail.set_icon_size(preset)
            effective_px = rails[0].icon_px() if rails else store.ICON_PX_DEFAULT
        else:
            clamped = max(store.ICON_PX_MIN, min(store.ICON_PX_MAX, int(px)))
            for rail in rails:
                rail.set_icon_px(clamped)
            if persist:
                store.set_icon_px(clamped)
            effective_px = clamped

        dlg = getattr(self, "_tbc_dialog", None)
        if dlg is not None and shiboken6.isValid(dlg):
            dlg.sync_icon_px(effective_px)
        self._tbc_refresh_rails_layout()

    def apply_toolbar_customization(
        self,
        which: str,
        order: list[str],
        hidden: list[str],
        *,
        persist: bool = True,
    ) -> None:
        """Reorder and show/hide icons on ``self.rail`` (``which='rail'``) or ``self.tray_rail`` (``which='tray'``)."""
        self._tbc_ensure_init()
        if which not in ("rail", "tray"):
            return

        if which == "rail":
            target = getattr(self, "rail", None)
            actions_map = self._tbc_rail_actions
            stock_keys = self._tbc_stock_rail_keys
            extra_keys = self._tbc_extra_rail_keys
        else:
            target = getattr(self, "tray_rail", None)
            actions_map = self._tbc_tray_actions
            stock_keys = self._tbc_stock_tray_keys
            extra_keys = []

        if target is None:
            return

        known = list(stock_keys) + list(extra_keys)
        known_set = set(known)
        extra_set = set(extra_keys)

        cur_order, cur_hidden = self._tbc_current_state(which)
        explicit_order = [k for k in _dedup_str(order) if k in known_set]
        explicit_order_set = set(explicit_order)
        explicit_hidden_set = {k for k in _dedup_str(hidden) if k in known_set}

        if explicit_order:
            norm_order = explicit_order + [k for k in known if k not in explicit_order_set]
            # Optional extra tools not mentioned in an explicit partial order stay hidden by default.
            hidden_set = set(explicit_hidden_set) | {k for k in extra_set if k not in explicit_order_set}
        else:
            norm_order = [k for k in cur_order if k in known_set] + [k for k in known if k not in set(cur_order)]
            hidden_set = set(explicit_hidden_set) | ({k for k in cur_hidden if k in extra_set})

        # Safety invariant: never allow an empty bar (always keep at least 1 icon visible).
        visible_keys = [k for k in norm_order if k not in hidden_set]
        if not visible_keys and norm_order:
            keep = norm_order[0]
            hidden_set.discard(keep)
            visible_keys = [keep]

        final_hidden = [k for k in norm_order if k in hidden_set]

        if self._tbc_is_stock_state(which, norm_order, final_hidden):
            self._tbc_apply_stock_bar(which)
            if persist:
                store.reset_toolbar_config(which)
            return

        visible_actions: list[QtGui.QAction] = []
        for key in visible_keys:
            act = actions_map.get(key)
            if act is None:
                continue
            self._tbc_icon_for_action(key, act)
            visible_actions.append(act)

        target.set_actions(visible_actions)
        pal = th.palette(getattr(self, "theme_name", "light"))
        target.retint(pal["text"], pal["accent_text"])
        self._tbc_state[which] = (norm_order, final_hidden)
        if persist:
            store.set_toolbar_config(which, norm_order, final_hidden)
        self._tbc_refresh_rails_layout()

    def reset_toolbar_customization(
        self,
        which: str | None = None,
        *,
        reset_icon_px: bool = True,
    ) -> None:
        """Restore stock order, stock visibility, and stock icon size (16 px / normal preset)."""
        self._tbc_ensure_init()
        targets = ("rail", "tray") if which is None else ((which,) if which in ("rail", "tray") else ())
        for key in targets:
            store.reset_toolbar_config(key)
            self._tbc_apply_stock_bar(key)

        if reset_icon_px:
            store.set_icon_px(None)
            store.set_ui_layout(icons="normal")
            for rail in self._tbc_all_rails():
                rail.set_icon_size("normal")

        dlg = getattr(self, "_tbc_dialog", None)
        if dlg is not None and shiboken6.isValid(dlg):
            dlg.refresh_from_host()

        self._tbc_refresh_rails_layout()

    def open_toolbar_customizer(
        self,
        initial_tab: str = "rail",
        modal: bool = False,
    ) -> ToolbarCustomizeDialog:
        """Open the live-preview Customize Icons & Size dialog on the requested tab ('rail' or 'tray')."""
        self._tbc_ensure_init()
        existing = getattr(self, "_tbc_dialog", None)
        if existing is not None and shiboken6.isValid(existing) and existing.isVisible():
            existing.select_tab(initial_tab)
            existing.raise_()
            existing.activateWindow()
            return existing

        dlg = ToolbarCustomizeDialog(self, initial_tab=initial_tab, parent=self)
        self._tbc_dialog = dlg
        if modal:
            dlg.exec()
        else:
            dlg.show()
            dlg.raise_()
            dlg.activateWindow()
        return dlg
