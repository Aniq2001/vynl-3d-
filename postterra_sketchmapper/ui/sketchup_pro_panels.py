"""SketchUp Pro Panels, Camera & Visibility mixin for MainWindow.

Provides four SketchUp Pro capabilities in a single self-contained mixin:
1. Outliner Panel (`_build_outliner_panel`, `refresh_outliner`):
   Hierarchical tree of Groups, Component Instances (including nested groups),
   Buildings, and 3D Models with live ancestor-preserving search, selection sync,
   double-click Edit Group / Zoom To, and a full right-click context menu.
2. Fog Panel (`_build_fog_panel`, `set_fog`, `fog_settings`, `sync_fog_from_project`,
   `_supro_apply_fog`):
   Display Fog toggle, Distance Start / End sliders, Use Background Color toggle,
   custom Fog Color picker, Project.fog persistence, and crash-free VTK 9 live
   atmospheric haze rendering (safe onscreen and in `QT_QPA_PLATFORM=offscreen`).
3. Two-Point Perspective (`set_two_point_perspective`, `is_two_point_perspective`):
   Architectural camera mode switching to perspective, leveling the horizon so
   `focal[2] == pos[2]` while preserving horizontal look distance & direction,
   and locking `ViewUp = (0, 0, 1)` so vertical edges stay razor-straight.
4. Hide / Unhide & View -> Hidden Objects (`su_hide_selection`, `su_unhide_selected`,
   `su_unhide_last`, `su_unhide_all`, `set_show_hidden_objects`, `show_hidden_objects`):
   SketchUp's LIFO hide stack plus translucent ghosted preview of hidden geometry.

Zero method-name collisions with other MainWindow mixins (verified by
`tests/test_window_parts.py`): all internal helpers are prefixed with `_supro_`.
"""
from __future__ import annotations

import numpy as np
import pyvista as pv
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from . import theme as th

DEFAULT_FOG_COLOR = [210, 222, 234]
DEFAULT_FOG_STATE = {
    "enabled": False,
    "start": 25.0,
    "end": 180.0,
    "use_bg": True,
    "color": list(DEFAULT_FOG_COLOR),
}

_GHOST_COLOR = "#7a9ec2"
_GHOST_EDGE_COLOR = "#4c7299"
_GHOST_OPACITY = 0.22


def _normalize_rgb(color, fallback=DEFAULT_FOG_COLOR) -> list[int]:
    """Convert an RGB sequence, hex string, or QColor into `[r, g, b]` ints in 0..255."""
    if isinstance(color, QtGui.QColor):
        if color.isValid():
            return [int(color.red()), int(color.green()), int(color.blue())]
        return list(fallback)
    if isinstance(color, str):
        qc = QtGui.QColor(color)
        if qc.isValid():
            return [int(qc.red()), int(qc.green()), int(qc.blue())]
        return list(fallback)
    try:
        vals = list(color)
        if len(vals) >= 3:
            # Support both 0..255 ints and 0..1 floats if all <= 1.0 and any float
            if all(isinstance(v, float) and 0.0 <= v <= 1.0 for v in vals[:3]) and any(0.0 < v < 1.0 for v in vals[:3]):
                return [max(0, min(255, int(round(v * 255.0)))) for v in vals[:3]]
            return [max(0, min(255, int(round(float(v))))) for v in vals[:3]]
    except (TypeError, ValueError):
        pass
    return list(fallback)


def _lerp_rgb(a: tuple[float, float, float], b: tuple[float, float, float], t: float) -> tuple[float, float, float]:
    t = max(0.0, min(1.0, float(t)))
    return (
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    )


def _hex_to_rgb_f(hex_color: str, fallback=(0.93, 0.94, 0.96)) -> tuple[float, float, float]:
    qc = QtGui.QColor(hex_color)
    if qc.isValid():
        r, g, b, _ = qc.getRgbF()
        return (float(r), float(g), float(b))
    return tuple(float(c) for c in fallback)


class _OutlinerTree(QtWidgets.QTreeWidget):
    """The Outliner's list: *shown*() is called when its panel is opened, with drag-and-drop reparenting."""

    def __init__(self, shown, *, can_drop=None, on_drop=None):
        super().__init__()
        self._shown = shown
        self._can_drop = can_drop
        self._on_drop = on_drop

    def showEvent(self, e):
        super().showEvent(e)
        self._shown()

    @staticmethod
    def _event_pos(event) -> QtCore.QPoint:
        return event.position().toPoint() if hasattr(event, "position") else event.pos()

    def _dragged_items(self) -> list[tuple[str, int]]:
        selected = self.selectedItems()
        sel_ids = {id(it) for it in selected}
        out: list[tuple[str, int]] = []
        for it in selected:
            anc = it.parent()
            skip = False
            while anc is not None:
                if id(anc) in sel_ids:
                    skip = True
                    break
                anc = anc.parent()
            if skip:
                continue
            data = it.data(0, Qt.UserRole)
            if isinstance(data, tuple) and len(data) == 2:
                out.append((str(data[0]), int(data[1])))
        return out

    @staticmethod
    def _parent_group_id(item: QtWidgets.QTreeWidgetItem | None) -> int | None:
        if item is None:
            return None
        p = item.parent()
        if p is None:
            return None
        pdata = p.data(0, Qt.UserRole)
        if isinstance(pdata, tuple) and len(pdata) == 2 and pdata[0] in ("group", "component"):
            return int(pdata[1])
        return None

    def _resolve_drop_target(self, pos: QtCore.QPoint) -> int | None:
        target_item = self.itemAt(pos)
        if target_item is None:
            return None
        indicator = self.dropIndicatorPosition()
        if indicator in (QtWidgets.QAbstractItemView.AboveItem, QtWidgets.QAbstractItemView.BelowItem):
            return self._parent_group_id(target_item)
        data = target_item.data(0, Qt.UserRole)
        if isinstance(data, tuple) and len(data) == 2 and data[0] in ("group", "component"):
            return int(data[1])
        return self._parent_group_id(target_item)

    def dragEnterEvent(self, event):
        if event.source() is not self:
            event.ignore()
            return
        super().dragEnterEvent(event)

    def dragMoveEvent(self, event):
        if event.source() is not self:
            event.ignore()
            return
        super().dragMoveEvent(event)
        items = self._dragged_items()
        if not items:
            event.ignore()
            return
        target_gid = self._resolve_drop_target(self._event_pos(event))
        if self._can_drop is not None and not self._can_drop(items, target_gid):
            event.ignore()
            return
        event.setDropAction(Qt.MoveAction)
        event.accept()

    def dropEvent(self, event):
        if event.source() is not self:
            event.ignore()
            return
        items = self._dragged_items()
        if not items or self._on_drop is None:
            event.ignore()
            return
        target_gid = self._resolve_drop_target(self._event_pos(event))
        if self._on_drop(items, target_gid):
            event.setDropAction(Qt.MoveAction)
            event.accept()
        else:
            event.ignore()


class SketchUpProPanels:
    """Mixed into MainWindow: Outliner, Fog, Two-Point Perspective, Hide/Unhide & Hidden Objects."""

    # ------------------------------------------------------------------ lifecycle & state
    def _init_su_pro_panels(self):
        """Initialize state for SketchUp Pro panels, camera mode, and hide/unhide stack."""
        self._su_hidden_stack: list[tuple[list[int], list[int]]] = []
        self._show_hidden_objects: bool = False
        self._two_point_active: bool = False
        self._fog_state: dict = {
            "enabled": False,
            "start": 25.0,
            "end": 180.0,
            "use_bg": True,
            "color": list(DEFAULT_FOG_COLOR),
        }
        self._supro_ghost_actors: list[str] = []
        self._supro_outliner_busy: bool = False
        self._supro_fog_busy: bool = False
        self._supro_fog_saved_ambient: tuple[float, float, float] | None = None
        if not hasattr(self, "hidden_ids"):
            self.hidden_ids = set()
        if not hasattr(self, "hidden_models"):
            self.hidden_models = set()
        if isinstance(getattr(self, "_hide_history", None), list):
            self._su_hidden_stack = self._hide_history  # one history with Edit > Hide / Unhide Last

    def _supro_ensure_state(self):
        if not hasattr(self, "_fog_state") or not hasattr(self, "_su_hidden_stack"):
            self._init_su_pro_panels()

    def _supro_hidden_b(self) -> set:
        if not hasattr(self, "hidden_ids"):
            self.hidden_ids = set()
        return self.hidden_ids

    def _supro_hidden_m(self) -> set:
        if not hasattr(self, "hidden_models"):
            self.hidden_models = set()
        return self.hidden_models

    def _supro_hidden_r(self) -> set:
        if not hasattr(self, "hidden_roof_ids"):
            self.hidden_roof_ids = set()
        return self.hidden_roof_ids

    # ================================================================== 1. Outliner Panel
    def _build_outliner_panel(self, lay: QtWidgets.QVBoxLayout):
        """Build SketchUp's hierarchical Outliner panel inside *lay*."""
        self._supro_ensure_state()

        self.outliner_search = QtWidgets.QLineEdit()
        self.outliner_search.setObjectName("OutlinerSearchEdit")
        self.outliner_search.setPlaceholderText("Filter groups, components, buildings, models…")
        self.outliner_search.setClearButtonEnabled(True)
        self.outliner_search.textChanged.connect(self._supro_outliner_filter)
        lay.addWidget(self.outliner_search)

        bar = QtWidgets.QHBoxLayout()
        bar.setContentsMargins(0, 0, 0, 0)
        bar.setSpacing(4)

        self.outliner_expand_btn = QtWidgets.QPushButton("Expand All")
        self.outliner_expand_btn.setObjectName("OutlinerExpandBtn")
        self.outliner_expand_btn.setToolTip("Expand every group and component branch")
        self.outliner_expand_btn.setCursor(Qt.PointingHandCursor)

        self.outliner_collapse_btn = QtWidgets.QPushButton("Collapse All")
        self.outliner_collapse_btn.setObjectName("OutlinerCollapseBtn")
        self.outliner_collapse_btn.setToolTip("Collapse all branches")
        self.outliner_collapse_btn.setCursor(Qt.PointingHandCursor)

        self.outliner_refresh_btn = QtWidgets.QPushButton("Refresh")
        self.outliner_refresh_btn.setObjectName("OutlinerRefreshBtn")
        self.outliner_refresh_btn.setToolTip("Refresh scene hierarchy")
        self.outliner_refresh_btn.setCursor(Qt.PointingHandCursor)

        bar.addWidget(self.outliner_expand_btn)
        bar.addWidget(self.outliner_collapse_btn)
        bar.addWidget(self.outliner_refresh_btn)
        lay.addLayout(bar)

        tree = _OutlinerTree(
            self._outliner_shown,
            can_drop=self._supro_outliner_can_drop,
            on_drop=self.outliner_reparent,
        )
        tree.setObjectName("OutlinerTree")
        tree.setColumnCount(1)
        tree.setHeaderHidden(True)
        tree.setUniformRowHeights(True)
        tree.setMinimumHeight(180)
        tree.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        tree.setVerticalScrollMode(QtWidgets.QAbstractItemView.ScrollPerPixel)
        tree.setDragEnabled(True)
        tree.setAcceptDrops(True)
        tree.setDropIndicatorShown(True)
        tree.setDragDropMode(QtWidgets.QAbstractItemView.InternalMove)
        tree.setDefaultDropAction(Qt.MoveAction)
        tree.setContextMenuPolicy(Qt.CustomContextMenu)
        tree.customContextMenuRequested.connect(self._supro_outliner_menu)
        tree.itemSelectionChanged.connect(self._supro_outliner_selection_changed)
        tree.itemDoubleClicked.connect(self._supro_outliner_double_clicked)
        self.outliner_tree = tree
        lay.addWidget(tree, 1)

        self.outliner_expand_btn.clicked.connect(tree.expandAll)
        self.outliner_collapse_btn.clicked.connect(tree.collapseAll)
        self.outliner_refresh_btn.clicked.connect(self.refresh_outliner)

        self.outliner_summary = QtWidgets.QLabel("")
        self.outliner_summary.setObjectName("OutlinerSummaryLabel")
        self.outliner_summary.setProperty("muted", True)
        self.outliner_summary.setWordWrap(True)
        lay.addWidget(self.outliner_summary)

        self.refresh_outliner()

    def _supro_outliner_icon(self, kind: str, *, muted: bool = False) -> QtGui.QIcon:
        pal = th.palette(getattr(self, "theme_name", "light"))
        color = pal.get("muted", "#777777") if muted else pal.get("text", "#222222")
        icon_map = {
            "group": "folder-open",
            "component": "components",
            "building": "roof",
            "roof": "roof",
            "model": "cube",
        }
        return th.icon(icon_map.get(kind, "cube"), color, 15)

    def _outliner_follow(self):
        """After a change: the Outliner is made again if it shows, else when it is next opened (in a big design that
        took longer than the edit itself)."""
        tree = getattr(self, "outliner_tree", None)
        if tree is None:
            return
        self._outliner_stale = True
        if self.synchronous or tree.isVisible():
            self._outliner_shown()

    def _outliner_shown(self):
        if getattr(self, "_outliner_stale", False):
            self._outliner_stale = False
            self.refresh_outliner()

    def refresh_outliner(self):
        """Rebuild the Outliner hierarchy tree from `self.project`."""
        self._supro_ensure_state()
        tree = getattr(self, "outliner_tree", None)
        if tree is None:
            return
        prj = getattr(self, "project", None)
        if prj is None:
            return

        # Remember currently expanded group/component nodes
        prev_expanded: set[int] = set()
        had_items = tree.topLevelItemCount() > 0

        def _collect_expanded(item: QtWidgets.QTreeWidgetItem):
            data = item.data(0, Qt.UserRole)
            if isinstance(data, tuple) and len(data) == 2 and data[0] in ("group", "component"):
                if item.isExpanded():
                    prev_expanded.add(data[1])
            for i in range(item.childCount()):
                _collect_expanded(item.child(i))

        for i in range(tree.topLevelItemCount()):
            _collect_expanded(tree.topLevelItem(i))

        hidden_b = self._supro_hidden_b()
        hidden_m = self._supro_hidden_m()
        hidden_r = self._supro_hidden_r()
        locked_b, locked_m = prj.locked_items() if hasattr(prj, "locked_items") else (set(), set())
        sel_b = set(self._selected_building_ids()) if hasattr(self, "_selected_building_ids") else set()
        sel_m = set(getattr(self, "selected_models", set()))
        sel_roof = self.selected_roof_building() if hasattr(self, "selected_roof_building") else None
        sel_roof_id = sel_roof.id if sel_roof is not None else None
        edit_path = set(getattr(self, "edit_path", ()))

        buildings = list(getattr(prj, "buildings", ()))
        models = list(getattr(prj, "models", ()))
        groups = list(getattr(prj, "groups", ()))
        b_by_id = {b.id: b for b in buildings}
        m_by_id = {m.id: m for m in models}
        g_ids = {g.id for g in groups}

        pal = th.palette(getattr(self, "theme_name", "light"))
        muted_brush = QtGui.QBrush(QtGui.QColor(pal.get("muted", "#777777")))

        def _format_flags(is_hidden: bool, is_locked: bool) -> str:
            parts = []
            if is_hidden:
                parts.append("(hidden)")
            if is_locked:
                parts.append("(locked)")
            return (" " + " ".join(parts)) if parts else ""

        def _make_building_item(b) -> QtWidgets.QTreeWidgetItem:
            name = b.name or f"Building #{b.id}"
            is_hid = b.id in hidden_b
            is_lck = b.id in locked_b
            label = f"[Building] {name}{_format_flags(is_hid, is_lck)}"
            it = QtWidgets.QTreeWidgetItem([label])
            it.setData(0, Qt.UserRole, ("building", b.id))
            it.setFlags((it.flags() | Qt.ItemIsDragEnabled) & ~Qt.ItemIsDropEnabled)
            it.setIcon(0, self._supro_outliner_icon("building", muted=is_hid))
            it.setToolTip(0, f"Building #{b.id}: {name}\n"
                             f"Area {b.area:,.1f} m² · Height {b.height:.2f} m · Tag: {b.layer}")
            if is_hid:
                f = it.font(0)
                f.setItalic(True)
                it.setFont(0, f)
                it.setForeground(0, muted_brush)
            return it

        def _make_roof_item(b) -> QtWidgets.QTreeWidgetItem:
            from .. import roofs

            r = b.roof
            bname = b.name or f"Building #{b.id}"
            rlabel = roofs.LABELS.get(r.spec.kind, r.spec.kind)
            is_hid = b.id in hidden_r
            is_lck = bool(r.spec.locked)
            label = f"[Roof] {rlabel} roof ({bname}){_format_flags(is_hid, is_lck)}"
            it = QtWidgets.QTreeWidgetItem([label])
            it.setData(0, Qt.UserRole, ("roof", b.id))
            it.setIcon(0, self._supro_outliner_icon("roof", muted=is_hid))
            it.setToolTip(0, f"{rlabel} roof of {bname}\n"
                             f"{'Locked to walls' if is_lck else 'Free of walls'}")
            if is_hid:
                f = it.font(0)
                f.setItalic(True)
                it.setFont(0, f)
                it.setForeground(0, muted_brush)
            return it

        def _make_model_item(m) -> QtWidgets.QTreeWidgetItem:
            name = m.name or f"Model #{m.id}"
            is_hid = m.id in hidden_m
            is_lck = m.id in locked_m
            label = f"[Model] {name}{_format_flags(is_hid, is_lck)}"
            it = QtWidgets.QTreeWidgetItem([label])
            it.setData(0, Qt.UserRole, ("model", m.id))
            it.setFlags((it.flags() | Qt.ItemIsDragEnabled) & ~Qt.ItemIsDropEnabled)
            it.setIcon(0, self._supro_outliner_icon("model", muted=is_hid))
            it.setToolTip(0, f"3D Model #{m.id}: {name}\n"
                             f"Triangles: {m.triangles:,} · Tag: {m.layer}")
            if is_hid:
                f = it.font(0)
                f.setItalic(True)
                it.setFont(0, f)
                it.setForeground(0, muted_brush)
            return it

        grouped_b: set[int] = set()
        grouped_m: set[int] = set()
        for g in groups:
            grouped_b.update(g.buildings)
            grouped_m.update(g.models)

        children_by_parent: dict[int | None, list] = {}
        for g in groups:
            parent_key = g.parent if g.parent in g_ids else None
            children_by_parent.setdefault(parent_key, []).append(g)

        visited_groups: set[int] = set()

        def _build_group_node(g) -> QtWidgets.QTreeWidgetItem:
            visited_groups.add(g.id)
            kind = "component" if g.is_component else "group"
            badge = "Component" if g.is_component else "Group"
            glabel = prj.group_label(g.id) if hasattr(prj, "group_label") else (g.name or f"Group #{g.id}")
            gb, gm = prj.group_items(g.id) if hasattr(prj, "group_items") else (set(g.buildings), set(g.models))
            is_hid = bool(gb or gm) and (gb <= hidden_b and gm <= hidden_m)
            is_lck = bool(g.locked)
            label = f"[{badge}] {glabel}{_format_flags(is_hid, is_lck)}"
            it = QtWidgets.QTreeWidgetItem([label])
            it.setData(0, Qt.UserRole, (kind, g.id))
            it.setFlags(it.flags() | Qt.ItemIsDragEnabled | Qt.ItemIsDropEnabled)
            it.setIcon(0, self._supro_outliner_icon(kind, muted=is_hid))
            f = it.font(0)
            f.setBold(True)
            if is_hid:
                f.setItalic(True)
                it.setForeground(0, muted_brush)
            it.setFont(0, f)
            count = len(gb) + len(gm)
            it.setToolTip(0, f"{badge}: {glabel}\n{count} item(s) · double-click to edit inside")

            for child_g in children_by_parent.get(g.id, ()):
                if child_g.id not in visited_groups:
                    it.addChild(_build_group_node(child_g))
            for bid in g.buildings:
                b = b_by_id.get(bid)
                if b is not None:
                    bi = _make_building_item(b)
                    it.addChild(bi)
                    bi.setSelected(bid in sel_b and bid != sel_roof_id)
                    if getattr(b, "roof", None) is not None:
                        ri = _make_roof_item(b)
                        it.addChild(ri)
                        ri.setSelected(bid == sel_roof_id)
            for mid in g.models:
                m = m_by_id.get(mid)
                if m is not None:
                    mi = _make_model_item(m)
                    it.addChild(mi)
                    mi.setSelected(mid in sel_m)

            it.setSelected(bool(gb or gm) and gb <= sel_b and gm <= sel_m and sel_roof_id is None)
            return it

        self._supro_outliner_busy = True
        tree.blockSignals(True)
        try:
            tree.clear()
            top_groups = []
            for g in children_by_parent.get(None, ()):
                if g.id not in visited_groups:
                    gi = _build_group_node(g)
                    tree.addTopLevelItem(gi)
                    top_groups.append((g.id, gi))
            # Any cyclic/orphan groups defensively placed at top level
            for g in groups:
                if g.id not in visited_groups:
                    gi = _build_group_node(g)
                    tree.addTopLevelItem(gi)
                    top_groups.append((g.id, gi))

            for b in buildings:
                if b.id not in grouped_b:
                    bi = _make_building_item(b)
                    tree.addTopLevelItem(bi)
                    bi.setSelected(b.id in sel_b and b.id != sel_roof_id)
                    if getattr(b, "roof", None) is not None:
                        ri = _make_roof_item(b)
                        tree.addTopLevelItem(ri)
                        ri.setSelected(b.id == sel_roof_id)
            for m in models:
                if m.id not in grouped_m:
                    mi = _make_model_item(m)
                    tree.addTopLevelItem(mi)
                    mi.setSelected(m.id in sel_m)

            # Restore expansion state (default expanded on first load or while editing)
            def _apply_expand(item: QtWidgets.QTreeWidgetItem):
                data = item.data(0, Qt.UserRole)
                if isinstance(data, tuple) and len(data) == 2 and data[0] in ("group", "component"):
                    gid = data[1]
                    item.setExpanded((gid in prev_expanded) or (gid in edit_path) or (not had_items))
                for i in range(item.childCount()):
                    _apply_expand(item.child(i))

            for i in range(tree.topLevelItemCount()):
                _apply_expand(tree.topLevelItem(i))
        finally:
            tree.blockSignals(False)
            self._supro_outliner_busy = False

        # Re-apply active search filter
        search_box = getattr(self, "outliner_search", None)
        if search_box is not None and search_box.text():
            self._supro_outliner_filter(search_box.text())

        # Update summary line
        summary = getattr(self, "outliner_summary", None)
        if summary is not None:
            n_hidden = len(hidden_b & set(b_by_id)) + len(hidden_m & set(m_by_id))
            parts = [
                f"{len(groups)} group{'s' if len(groups) != 1 else ''}",
                f"{len(buildings)} building{'s' if len(buildings) != 1 else ''}",
                f"{len(models)} model{'s' if len(models) != 1 else ''}",
            ]
            if n_hidden:
                parts.append(f"{n_hidden} hidden")
            summary.setText(" · ".join(parts))

    def _supro_outliner_filter(self, text: str = ""):
        """Filter Outliner tree items live while preserving ancestor branches of matching children."""
        tree = getattr(self, "outliner_tree", None)
        if tree is None:
            return
        needle = (text or "").strip().lower()

        def _set_subtree_visible(item: QtWidgets.QTreeWidgetItem, visible: bool):
            item.setHidden(not visible)
            for i in range(item.childCount()):
                _set_subtree_visible(item.child(i), visible)

        def _visit(item: QtWidgets.QTreeWidgetItem) -> bool:
            if not needle:
                item.setHidden(False)
                for i in range(item.childCount()):
                    _visit(item.child(i))
                return True
            self_match = needle in item.text(0).lower()
            child_match = False
            for i in range(item.childCount()):
                if _visit(item.child(i)):
                    child_match = True
            if self_match and not child_match and item.childCount() > 0:
                # A matching group/component shows its contents so the user can inspect it
                for i in range(item.childCount()):
                    _set_subtree_visible(item.child(i), True)
            visible = self_match or child_match
            item.setHidden(not visible)
            if child_match:
                item.setExpanded(True)
            return visible

        for i in range(tree.topLevelItemCount()):
            _visit(tree.topLevelItem(i))

    def _supro_outliner_can_drop(self, items, target_gid: int | None) -> bool:
        """Check whether *items* can be reparented into *target_gid* (None: top level) without cycles or locks."""
        prj = getattr(self, "project", None)
        if prj is None or not hasattr(prj, "can_reparent"):
            return False
        any_valid = False
        for entry in items or ():
            if not isinstance(entry, (tuple, list)) or len(entry) != 2:
                continue
            ok, reason = prj.can_reparent(entry[0], entry[1], target_gid)
            if ok:
                any_valid = True
            elif reason != "noop":
                return False
        return any_valid

    def outliner_reparent(self, items, target_gid: int | None = None) -> bool:
        """Reparent Outliner *items* into *target_gid* (None: un-nest to top level) with undo/redo & UI refresh."""
        prj = getattr(self, "project", None)
        if prj is None or not hasattr(prj, "reparent_items"):
            return False
        try:
            moved = prj.reparent_items(items, target_gid, checkpoint=True)
        except ValueError as e:
            if hasattr(self, "statusBar"):
                self.statusBar().showMessage(str(e))
            if hasattr(self, "_hint"):
                self._hint(str(e))
            return False
        if not moved:
            return False
        if hasattr(self, "_trim_context"):
            self._trim_context()
        if hasattr(self, "_after_model_change"):
            self._after_model_change()
        else:
            if hasattr(self, "render_model"):
                self.render_model()
            if hasattr(self, "render_outlines"):
                self.render_outlines()
        if hasattr(self, "_sync_group_actions"):
            self._sync_group_actions()
        self.refresh_outliner()
        if hasattr(self, "_refresh_tray"):
            self._refresh_tray()
        if hasattr(self, "statusBar"):
            dest = f"'{prj.group_label(target_gid)}'" if target_gid is not None else "top level"
            noun = "item" if moved == 1 else "items"
            self.statusBar().showMessage(f"Moved {moved} {noun} to {dest} (Ctrl+Z to undo)")
        return True

    def _supro_outliner_selection_changed(self):
        if getattr(self, "_supro_outliner_busy", False):
            return
        tree = getattr(self, "outliner_tree", None)
        if tree is None:
            return
        items = tree.selectedItems()
        if not items:
            return

        prj = self.project
        bids: set[int] = set()
        rids: list[int] = []
        mids: set[int] = set()
        single_group = None
        for it in items:
            data = it.data(0, Qt.UserRole)
            if not isinstance(data, tuple) or len(data) != 2:
                continue
            kind, key = data
            if kind in ("group", "component"):
                gb, gm = prj.group_items(key) if hasattr(prj, "group_items") else (set(), set())
                bids |= set(gb)
                mids |= set(gm)
                if len(items) == 1:
                    single_group = key
            elif kind == "building":
                bids.add(key)
            elif kind == "roof":
                rids.append(key)
            elif kind == "model":
                mids.add(key)

        self._supro_outliner_busy = True
        try:
            if len(rids) == 1 and not bids and not mids and single_group is None and hasattr(self, "select_roof"):
                self.select_roof(rids[0])
                return
            if hasattr(self, "clear_roof_selection"):
                self.clear_roof_selection()
            bids |= set(rids)
            if single_group is not None and hasattr(self, "select_group"):
                self.select_group(single_group)
            elif hasattr(self, "_set_selection"):
                self._set_selection(bids, mids)
            elif len(bids) == 1 and not mids and hasattr(self, "_select_building"):
                self._select_building(next(iter(bids)))
            elif len(mids) == 1 and not bids and hasattr(self, "_select_model"):
                self._select_model(next(iter(mids)))
        finally:
            self._supro_outliner_busy = False

    def _supro_outliner_double_clicked(self, item: QtWidgets.QTreeWidgetItem, _column: int):
        data = item.data(0, Qt.UserRole)
        if not isinstance(data, tuple) or len(data) != 2:
            return
        kind, key = data
        if kind in ("group", "component"):
            if hasattr(self, "open_group"):
                self.open_group(key)
                self.refresh_outliner()
        elif kind == "building":
            if hasattr(self, "zoom_to_building"):
                self.zoom_to_building(key)
        elif kind == "roof":
            if hasattr(self, "zoom_to_roof"):
                self.zoom_to_roof(key)
        elif kind == "model":
            if hasattr(self, "zoom_to_items"):
                self.zoom_to_items(mids=[key])

    def _supro_outliner_menu(self, pos: QtCore.QPoint):
        tree = getattr(self, "outliner_tree", None)
        if tree is None:
            return
        item = tree.itemAt(pos)
        if item is None:
            return
        data = item.data(0, Qt.UserRole)
        if not isinstance(data, tuple) or len(data) != 2:
            return
        kind, key = data
        prj = self.project
        hidden_b = self._supro_hidden_b()
        hidden_m = self._supro_hidden_m()
        hidden_r = self._supro_hidden_r()
        menu = QtWidgets.QMenu(tree)

        if kind in ("group", "component"):
            g = prj.group(key) if hasattr(prj, "group") else None
            if g is None:
                return
            gb, gm = prj.group_items(key) if hasattr(prj, "group_items") else (set(), set())
            is_hidden = bool(gb or gm) and (gb <= hidden_b and gm <= hidden_m)

            edit_act = menu.addAction("Edit Group", lambda gid=key: (self.open_group(gid), self.refresh_outliner()))
            edit_act.setEnabled(not g.locked and hasattr(self, "open_group"))

            if is_hidden:
                menu.addAction("Unhide", lambda b=sorted(gb), m=sorted(gm): self._supro_unhide_ids(b, m))
            else:
                menu.addAction("Hide", lambda b=sorted(gb), m=sorted(gm): self._supro_hide_ids(b, m))

            def _toggle_group_lock(gid=key, new_state=not g.locked):
                prj.set_group_locked(gid, new_state)
                if hasattr(self, "_sync_group_actions"):
                    self._sync_group_actions()
                if hasattr(self, "_tree_timer"):
                    self._tree_timer.start()
                self.refresh_outliner()
                if hasattr(self, "_refresh_tray"):
                    self._refresh_tray()

            menu.addAction("Unlock" if g.locked else "Lock", _toggle_group_lock)

            def _explode_group(gid=key):
                if hasattr(self, "select_group"):
                    self.select_group(gid)
                if hasattr(self, "explode_selected"):
                    self.explode_selected()
                self.refresh_outliner()

            exp_act = menu.addAction("Explode Group", _explode_group)
            exp_act.setEnabled(not g.locked and hasattr(self, "explode_selected"))

            menu.addSeparator()
            menu.addAction("Zoom To", lambda b=sorted(gb), m=sorted(gm): self.zoom_to_items(b, m))

            def _delete_group(b=sorted(gb), m=sorted(gm)):
                if hasattr(self, "delete_items"):
                    self.delete_items(b, m)
                self.refresh_outliner()

            del_act = menu.addAction("Delete", _delete_group)
            del_act.setEnabled(not g.locked)

        elif kind == "building":
            b = prj.building(key) if hasattr(prj, "building") else None
            if b is None:
                return
            is_hidden = key in hidden_b
            lay_obj = prj.layer(b.layer) if hasattr(prj, "layer") else None
            is_locked = bool(lay_obj.locked) if lay_obj is not None else False

            if is_hidden:
                menu.addAction("Unhide", lambda bid=key: self._supro_unhide_ids([bid], []))
            else:
                menu.addAction("Hide", lambda bid=key: self._supro_hide_ids([bid], []))

            if lay_obj is not None and hasattr(prj, "set_layer_locked"):
                def _toggle_b_lock(lname=b.layer, new_state=not is_locked):
                    prj.set_layer_locked(lname, new_state)
                    if hasattr(self, "_refresh_layers"):
                        self._refresh_layers()
                    self.refresh_outliner()

                lck_act = menu.addAction("Unlock" if is_locked else "Lock", _toggle_b_lock)
                lck_act.setToolTip(f"Toggle lock on tag '{b.layer}'")

            menu.addSeparator()
            menu.addAction("Zoom To", lambda bid=key: self.zoom_to_building(bid))
            menu.addAction("Delete", lambda bid=key: (self.delete_items([bid], []), self.refresh_outliner()))

        elif kind == "roof":
            b = prj.building(key) if hasattr(prj, "building") else None
            if b is None or b.roof is None:
                return
            is_hidden = key in hidden_r
            if is_hidden:
                menu.addAction("Show roof", lambda bid=key: (self.set_roof_hidden(bid, False), self.refresh_outliner()))
            else:
                menu.addAction("Hide roof", lambda bid=key: (self.set_roof_hidden(bid, True), self.refresh_outliner()))
            if hasattr(self, "_roof_lock_menu_item"):
                self._roof_lock_menu_item(menu, b)
            menu.addSeparator()
            menu.addAction("Zoom To", lambda bid=key: self.zoom_to_roof(bid))
            menu.addAction("Delete roof", lambda bid=key: (self.select_roof(bid), self.delete_selected_roof(),
                                                           self.refresh_outliner()))

        elif kind == "model":
            m = prj.model(key) if hasattr(prj, "model") else None
            if m is None:
                return
            is_hidden = key in hidden_m
            lay_obj = prj.layer(m.layer) if hasattr(prj, "layer") else None
            is_locked = bool(lay_obj.locked) if lay_obj is not None else False

            if is_hidden:
                menu.addAction("Unhide", lambda mid=key: self._supro_unhide_ids([], [mid]))
            else:
                menu.addAction("Hide", lambda mid=key: self._supro_hide_ids([], [mid]))

            if lay_obj is not None and hasattr(prj, "set_layer_locked"):
                def _toggle_m_lock(lname=m.layer, new_state=not is_locked):
                    prj.set_layer_locked(lname, new_state)
                    if hasattr(self, "_refresh_layers"):
                        self._refresh_layers()
                    self.refresh_outliner()

                lck_act = menu.addAction("Unlock" if is_locked else "Lock", _toggle_m_lock)
                lck_act.setToolTip(f"Toggle lock on tag '{m.layer}'")

            menu.addSeparator()
            menu.addAction("Zoom To", lambda mid=key: self.zoom_to_items(mids=[mid]))
            menu.addAction("Delete", lambda mid=key: (self.delete_items([], [mid]), self.refresh_outliner()))

        if hidden_b or hidden_m or hidden_r:
            menu.addSeparator()
            menu.addAction("Unhide All", self.su_unhide_all)

        if not menu.isEmpty():
            menu = th.round_menu(menu) if hasattr(th, "round_menu") else menu
            menu.exec(tree.viewport().mapToGlobal(pos))
            menu.deleteLater()

    # ================================================================== 2. Fog Panel
    def _build_fog_panel(self, lay: QtWidgets.QVBoxLayout):
        """Build SketchUp's Fog panel inside *lay*."""
        self._supro_ensure_state()
        st = self._fog_state

        self.fog_enable_chk = QtWidgets.QCheckBox("Display Fog")
        self.fog_enable_chk.setObjectName("FogEnableCheck")
        self.fog_enable_chk.setChecked(bool(st["enabled"]))
        self.fog_enable_chk.toggled.connect(self._supro_fog_ui_changed)
        lay.addWidget(self.fog_enable_chk)

        form = QtWidgets.QFormLayout()
        form.setSpacing(6)

        start_row = QtWidgets.QHBoxLayout()
        self.fog_start_slider = QtWidgets.QSlider(Qt.Horizontal)
        self.fog_start_slider.setObjectName("FogStartSlider")
        self.fog_start_slider.setRange(0, 500)
        self.fog_start_slider.setValue(int(round(st["start"])))
        self.fog_start_label = QtWidgets.QLabel(f"{int(round(st['start']))} m")
        self.fog_start_label.setObjectName("FogStartLabel")
        self.fog_start_label.setMinimumWidth(46)
        self.fog_start_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        start_row.addWidget(self.fog_start_slider, 1)
        start_row.addWidget(self.fog_start_label)
        form.addRow("Start", start_row)

        end_row = QtWidgets.QHBoxLayout()
        self.fog_end_slider = QtWidgets.QSlider(Qt.Horizontal)
        self.fog_end_slider.setObjectName("FogEndSlider")
        self.fog_end_slider.setRange(1, 1000)
        self.fog_end_slider.setValue(int(round(st["end"])))
        self.fog_end_label = QtWidgets.QLabel(f"{int(round(st['end']))} m")
        self.fog_end_label.setObjectName("FogEndLabel")
        self.fog_end_label.setMinimumWidth(46)
        self.fog_end_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        end_row.addWidget(self.fog_end_slider, 1)
        end_row.addWidget(self.fog_end_label)
        form.addRow("End", end_row)

        lay.addLayout(form)

        self.fog_use_bg_chk = QtWidgets.QCheckBox("Use background color")
        self.fog_use_bg_chk.setObjectName("FogUseBgCheck")
        self.fog_use_bg_chk.setChecked(bool(st["use_bg"]))
        self.fog_use_bg_chk.toggled.connect(self._supro_fog_ui_changed)
        lay.addWidget(self.fog_use_bg_chk)

        self.fog_color_btn = QtWidgets.QPushButton("Fog Color…")
        self.fog_color_btn.setObjectName("FogColorBtn")
        self.fog_color_btn.setCursor(Qt.PointingHandCursor)
        self.fog_color_btn.clicked.connect(self._supro_pick_fog_color)
        lay.addWidget(self.fog_color_btn)

        note = QtWidgets.QLabel("Blends the 3D horizon and atmosphere with distance fog. "
                                "Uncheck 'Use background color' to pick a custom tint.")
        note.setWordWrap(True)
        note.setProperty("muted", True)
        lay.addWidget(note)

        self.fog_start_slider.valueChanged.connect(self._supro_fog_ui_changed)
        self.fog_end_slider.valueChanged.connect(self._supro_fog_ui_changed)
        self._supro_sync_fog_widgets()

    def _supro_update_fog_color_btn(self):
        btn = getattr(self, "fog_color_btn", None)
        if btn is None:
            return
        r, g, b = _normalize_rgb(self._fog_state.get("color", DEFAULT_FOG_COLOR))
        fg = "#111111" if (r * 299 + g * 587 + b * 114) / 1000.0 > 135 else "#ffffff"
        btn.setEnabled(not bool(self._fog_state.get("use_bg", True)))
        btn.setText(f"Fog Color  #{r:02x}{g:02x}{b:02x}")
        btn.setStyleSheet(
            f"QPushButton#FogColorBtn {{ background: rgb({r},{g},{b}); color: {fg}; "
            f"border-radius: 6px; padding: 4px 8px; }}"
            f"QPushButton#FogColorBtn:disabled {{ opacity: 0.55; }}"
        )

    def _supro_sync_fog_widgets(self):
        """Sync Fog panel controls from `self._fog_state` without re-triggering updates."""
        self._supro_ensure_state()
        st = self._fog_state
        self._supro_fog_busy = True
        try:
            if getattr(self, "fog_enable_chk", None) is not None:
                self.fog_enable_chk.setChecked(bool(st["enabled"]))
            if getattr(self, "fog_start_slider", None) is not None:
                sv = int(round(st["start"]))
                self.fog_start_slider.setValue(sv)
                if getattr(self, "fog_start_label", None) is not None:
                    self.fog_start_label.setText(f"{sv} m")
            if getattr(self, "fog_end_slider", None) is not None:
                ev = int(round(st["end"]))
                self.fog_end_slider.setValue(ev)
                if getattr(self, "fog_end_label", None) is not None:
                    self.fog_end_label.setText(f"{ev} m")
            if getattr(self, "fog_use_bg_chk", None) is not None:
                self.fog_use_bg_chk.setChecked(bool(st["use_bg"]))
            self._supro_update_fog_color_btn()
        finally:
            self._supro_fog_busy = False

    def _supro_fog_ui_changed(self, *_):
        if getattr(self, "_supro_fog_busy", False):
            return
        start = float(self.fog_start_slider.value()) if getattr(self, "fog_start_slider", None) is not None else self._fog_state["start"]
        end = float(self.fog_end_slider.value()) if getattr(self, "fog_end_slider", None) is not None else self._fog_state["end"]
        if end <= start:
            end = min(1000.0, start + 1.0)
        enabled = bool(self.fog_enable_chk.isChecked()) if getattr(self, "fog_enable_chk", None) is not None else self._fog_state["enabled"]
        use_bg = bool(self.fog_use_bg_chk.isChecked()) if getattr(self, "fog_use_bg_chk", None) is not None else self._fog_state["use_bg"]
        self.set_fog(enabled, start=start, end=end, use_bg=use_bg)

    def _supro_pick_fog_color(self):
        self._supro_ensure_state()
        r, g, b = _normalize_rgb(self._fog_state.get("color", DEFAULT_FOG_COLOR))
        picked = QtWidgets.QColorDialog.getColor(QtGui.QColor(r, g, b), self, "Select Fog Color")
        if picked.isValid():
            self.set_fog(use_bg=False, color=(picked.red(), picked.green(), picked.blue()))

    def fog_settings(self) -> dict:
        """Return a copy of the active fog configuration dict."""
        self._supro_ensure_state()
        st = self._fog_state
        return {
            "enabled": bool(st.get("enabled", False)),
            "start": float(st.get("start", 25.0)),
            "end": float(st.get("end", 180.0)),
            "use_bg": bool(st.get("use_bg", True)),
            "color": list(_normalize_rgb(st.get("color", DEFAULT_FOG_COLOR))),
        }

    def set_fog(self, enabled=None, *, start=None, end=None, use_bg=None, color=None) -> dict:
        """Update fog settings, persist to `project.fog` if available, sync UI, and apply to VTK."""
        self._supro_ensure_state()
        st = self._fog_state
        if enabled is not None:
            st["enabled"] = bool(enabled)
        if start is not None:
            st["start"] = float(max(0.0, min(500.0, float(start))))
        if end is not None:
            st["end"] = float(max(1.0, min(1000.0, float(end))))
        if st["end"] <= st["start"]:
            st["end"] = min(1000.0, st["start"] + 1.0)
        if use_bg is not None:
            st["use_bg"] = bool(use_bg)
        if color is not None:
            st["color"] = _normalize_rgb(color)

        prj = getattr(self, "project", None)
        if prj is not None and hasattr(prj, "fog"):
            prj.fog = self.fog_settings()

        self._supro_sync_fog_widgets()
        self._supro_apply_fog()
        return self.fog_settings()

    def sync_fog_from_project(self) -> dict:
        """Load fog settings from `self.project.fog` (e.g. after opening a project) and apply."""
        self._supro_ensure_state()
        prj = getattr(self, "project", None)
        saved = getattr(prj, "fog", None) if prj is not None else None
        if isinstance(saved, dict) and saved:
            self._fog_state = {
                "enabled": bool(saved.get("enabled", False)),
                "start": float(max(0.0, min(500.0, float(saved.get("start", 25.0))))),
                "end": float(max(1.0, min(1000.0, float(saved.get("end", 180.0))))),
                "use_bg": bool(saved.get("use_bg", True)),
                "color": _normalize_rgb(saved.get("color", DEFAULT_FOG_COLOR)),
            }
            if self._fog_state["end"] <= self._fog_state["start"]:
                self._fog_state["end"] = min(1000.0, self._fog_state["start"] + 1.0)
        else:
            self._fog_state = {
                "enabled": False,
                "start": 25.0,
                "end": 180.0,
                "use_bg": True,
                "color": list(DEFAULT_FOG_COLOR),
            }
        self._supro_sync_fog_widgets()
        self._supro_apply_fog()
        return self.fog_settings()

    def _supro_fog_bg_rgb(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        vs = getattr(self, "view_style", None)
        if vs is None:
            vs = th.view_style(getattr(self, "theme_name", "light"))
        if getattr(self, "is_presenting", False):
            return _hex_to_rgb_f(vs.sky_bottom), _hex_to_rgb_f(vs.sky_top)
        return _hex_to_rgb_f(vs.bg), _hex_to_rgb_f(vs.bg_top)

    def _supro_apply_fog(self):
        """Apply (or cleanly remove) live atmospheric fog on VTK 9 renderers."""
        self._supro_ensure_state()
        plotter = getattr(self, "plotter", None)
        main_view = getattr(self, "main_view", None)
        if plotter is None or main_view is None:
            return
        ren = main_view.renderer
        if ren is None:
            return

        # Apply to main 3D renderer and any extra non-plan 3D renderers
        views = getattr(self, "order", None) or [main_view]
        is_plan_fn = getattr(self, "_is_plan", None)
        target_rens = []
        for v in views:
            if is_plan_fn is not None and is_plan_fn(v):
                continue
            r = getattr(v, "renderer", None)
            if r is not None and r not in target_rens:
                target_rens.append(r)
        if ren not in target_rens:
            target_rens.insert(0, ren)

        st = self._fog_state
        bg_bot_orig, bg_top_orig = self._supro_fog_bg_rgb()

        if not st.get("enabled", False):
            saved_amb = self._supro_fog_saved_ambient
            for r in target_rens:
                r.GradientBackgroundOn()
                r.SetBackground(*bg_bot_orig)
                r.SetBackground2(*bg_top_orig)
                if saved_amb is not None and hasattr(r, "SetAmbient"):
                    r.SetAmbient(*saved_amb)
            self._supro_fog_saved_ambient = None
            shade = getattr(self, "_view_shade", None)
            if shade is not None:
                shade.set_fog(None)
            plotter.render()
            return

        if self._supro_fog_saved_ambient is None and hasattr(ren, "GetAmbient"):
            self._supro_fog_saved_ambient = tuple(float(c) for c in ren.GetAmbient())

        if st.get("use_bg", True):
            fog_rgb = bg_bot_orig
        else:
            r8, g8, b8 = _normalize_rgb(st.get("color", DEFAULT_FOG_COLOR))
            fog_rgb = (r8 / 255.0, g8 / 255.0, b8 / 255.0)

        start = float(st.get("start", 25.0))
        end = max(start + 1.0, float(st.get("end", 180.0)))
        span = end - start
        near_factor = max(0.0, min(1.0, 1.0 - start / 500.0))
        span_factor = max(0.0, min(1.0, 1.0 - span / 1000.0))
        strength = max(0.45, min(0.95, 0.45 + 0.50 * (0.6 * near_factor + 0.4 * span_factor)))

        bg_bot = _lerp_rgb(bg_bot_orig, fog_rgb, min(1.0, strength + 0.12))
        bg_top = _lerp_rgb(bg_top_orig, fog_rgb, strength)
        base_amb = self._supro_fog_saved_ambient or (1.0, 1.0, 1.0)
        fog_amb = _lerp_rgb(base_amb, fog_rgb, 0.28 * strength)

        for r in target_rens:
            r.GradientBackgroundOn()
            r.SetBackground(*bg_bot)
            r.SetBackground2(*bg_top)
            if hasattr(r, "SetAmbient"):
                r.SetAmbient(*fog_amb)

        # the design itself: clear before Start, the fog's colour past End (view_shade.py). In the background colour it
        # fades into the sky behind it; in a colour of its own, into exactly that colour.
        from .. import view_shade

        if view_shade.works()[0]:
            own = not st.get("use_bg", True)
            view_shade.of(self).set_fog(start, end, fog_rgb if own else bg_bot, fog_rgb if own else bg_top, not own)

        plotter.render()

    # ================================================================== 3. Two-Point Perspective
    def is_two_point_perspective(self) -> bool:
        """Whether Two-Point Perspective architectural camera mode is active."""
        return bool(getattr(self, "_two_point_active", False))

    def set_two_point_perspective(self, on: bool = True) -> bool:
        """Enable or disable SketchUp's Two-Point Perspective mode (verticals strictly upright)."""
        self._supro_ensure_state()
        on = bool(on)
        self._two_point_active = on

        act = getattr(self, "two_point_act", None)
        if act is not None and act.isCheckable() and act.isChecked() != on:
            act.blockSignals(True)
            act.setChecked(on)
            act.blockSignals(False)

        if not on:
            if hasattr(self, "statusBar"):
                self.statusBar().showMessage("Two-Point Perspective off")
            return False

        view = getattr(self, "main_view", None)
        plotter = getattr(self, "plotter", None)
        if view is None or view.renderer is None:
            return self._two_point_active

        cam = view.renderer.GetActiveCamera()
        if cam is None:
            return self._two_point_active

        # Switch to perspective projection cleanly
        if hasattr(self, "parallel_3d"):
            self.parallel_3d = False
        persp_act = getattr(self, "perspective_act", None)
        if persp_act is not None and persp_act.isCheckable():
            persp_act.blockSignals(True)
            persp_act.setChecked(True)
            persp_act.blockSignals(False)
        par_act = getattr(self, "parallel_act", None)
        if par_act is not None and par_act.isCheckable():
            par_act.blockSignals(True)
            par_act.setChecked(False)
            par_act.blockSignals(False)

        if cam.GetParallelProjection():
            f_old = np.array(cam.GetFocalPoint(), float)
            p_old = np.array(cam.GetPosition(), float)
            dist = max(float(np.linalg.norm(p_old - f_old)), 1e-6)
            half = max(float(np.tan(np.radians(cam.GetViewAngle()) / 2.0)), 1e-6)
            scale = max(float(cam.GetParallelScale()), 1e-3)
            cam.SetPosition(*(f_old + (p_old - f_old) / dist * (scale / half)))
            cam.SetParallelProjection(False)

        pos = np.array(cam.GetPosition(), float)
        focal = np.array(cam.GetFocalPoint(), float)
        dx = float(focal[0] - pos[0])
        dy = float(focal[1] - pos[1])
        h_dist = float(np.hypot(dx, dy))

        if h_dist < 1e-6:
            # Looking straight vertically (e.g. from Top view): pick horizontal forward from ViewUp
            up = np.array(cam.GetViewUp(), float)
            ux, uy = float(up[0]), float(up[1])
            u_norm = float(np.hypot(ux, uy))
            if u_norm < 1e-6:
                ux, uy = 0.0, 1.0
            else:
                ux, uy = ux / u_norm, uy / u_norm
            dist = max(float(np.linalg.norm(focal - pos)), 10.0)
            new_focal = (float(pos[0] + ux * dist), float(pos[1] + uy * dist), float(pos[2]))
        else:
            # Level the horizon so focal[2] == pos[2], preserving horizontal look distance & direction
            new_focal = (float(focal[0]), float(focal[1]), float(pos[2]))

        cam.SetPosition(float(pos[0]), float(pos[1]), float(pos[2]))
        cam.SetFocalPoint(*new_focal)
        cam.SetViewUp(0.0, 0.0, 1.0)
        view.renderer.ResetCameraClippingRange()

        if plotter is not None:
            plotter.render()
        if hasattr(self, "statusBar"):
            self.statusBar().showMessage("Two-Point Perspective: verticals stay straight (Orbit restores free 3D view)")
        return True

    def _supro_keep_two_point_level(self, cam) -> bool:
        """Keep the camera horizon strictly level (focal.z == pos.z, ViewUp == +Z) while Two-Point Perspective is
        active, so panning and zooming never drift out of plumb."""
        if not getattr(self, "_two_point_active", False) or cam is None or cam.GetParallelProjection():
            return False
        pos = np.array(cam.GetPosition(), float)
        focal = np.array(cam.GetFocalPoint(), float)
        dist = max(float(np.linalg.norm(focal - pos)), 1e-6)
        horiz = np.array([focal[0] - pos[0], focal[1] - pos[1], 0.0], float)
        hlen = float(np.linalg.norm(horiz))
        if hlen > 1e-9:
            horiz = horiz / hlen
        else:
            horiz = np.array([0.0, 1.0, 0.0], float)
        cam.SetFocalPoint(float(pos[0] + horiz[0] * dist), float(pos[1] + horiz[1] * dist), float(pos[2]))
        cam.SetViewUp(0.0, 0.0, 1.0)
        cam.OrthogonalizeViewUp()
        return True

    # ================================================================== 4. Hide / Unhide & Hidden Objects
    def _supro_after_visibility_change(self, msg: str = ""):
        self._snap_cache = None
        if hasattr(self, "render_model"):
            self.render_model()
        if hasattr(self, "render_stickers"):
            self.render_stickers()
        if hasattr(self, "render_outlines"):
            self.render_outlines()
        if self.show_hidden_objects():
            self._supro_render_hidden_ghosts()
        else:
            self._supro_clear_hidden_ghosts()
        if hasattr(self, "_tree_timer"):
            self._tree_timer.start()
        if hasattr(self, "_sync_selected_building_box"):
            self._sync_selected_building_box()
        if hasattr(self, "_sync_model_box"):
            self._sync_model_box()
        self.refresh_outliner()
        if hasattr(self, "render_photo_grips"):
            self.render_photo_grips()
        if msg and hasattr(self, "statusBar"):
            self.statusBar().showMessage(msg)
        if getattr(self, "plotter", None) is not None:
            self.plotter.render()

    def _supro_hide_ids(self, bids, mids) -> int:
        self._supro_ensure_state()
        hidden_b = self._supro_hidden_b()
        hidden_m = self._supro_hidden_m()
        new_b = [int(i) for i in bids if int(i) not in hidden_b]
        new_m = [int(i) for i in mids if int(i) not in hidden_m]
        if not new_b and not new_m:
            if hasattr(self, "statusBar"):
                self.statusBar().showMessage("Nothing to hide")
            return 0
        hidden_b.update(new_b)
        hidden_m.update(new_m)
        self._su_hidden_stack.append((set(new_b), set(new_m)))

        if hasattr(self, "_set_selection") and hasattr(self, "_selected_building_ids"):
            rem_b = set(self._selected_building_ids()) - set(new_b)
            rem_m = set(getattr(self, "selected_models", set())) - set(new_m)
            self._set_selection(rem_b, rem_m)

        count = len(new_b) + len(new_m)
        self._supro_after_visibility_change(
            f"Hidden {count} object(s) · Edit › Unhide › Last or All to restore"
        )
        return count

    def _supro_unhide_ids(self, bids, mids) -> int:
        self._supro_ensure_state()
        hidden_b = self._supro_hidden_b()
        hidden_m = self._supro_hidden_m()
        rest_b = [int(i) for i in bids if int(i) in hidden_b]
        rest_m = [int(i) for i in mids if int(i) in hidden_m]
        if not rest_b and not rest_m:
            if hasattr(self, "statusBar"):
                self.statusBar().showMessage("No hidden items to unhide")
            return 0
        hidden_b.difference_update(rest_b)
        hidden_m.difference_update(rest_m)
        count = len(rest_b) + len(rest_m)
        self._supro_after_visibility_change(f"Unhid {count} object(s)")
        return count

    def su_hide_selection(self) -> int:
        """Hide selected buildings & models, push batch onto LIFO hide stack, and return count hidden."""
        self._supro_ensure_state()
        bids, mids = self._selection() if hasattr(self, "_selection") else ([], [])
        return self._supro_hide_ids(bids, mids)

    def su_unhide_last(self) -> int:
        """Pop the most recent hidden batch from the LIFO stack and restore it."""
        self._supro_ensure_state()
        hidden_b = self._supro_hidden_b()
        hidden_m = self._supro_hidden_m()

        while self._su_hidden_stack:
            bids, mids = self._su_hidden_stack.pop()
            rest_b = [int(i) for i in bids if int(i) in hidden_b]
            rest_m = [int(i) for i in mids if int(i) in hidden_m]
            if rest_b or rest_m:
                hidden_b.difference_update(rest_b)
                hidden_m.difference_update(rest_m)
                count = len(rest_b) + len(rest_m)
                self._supro_after_visibility_change(f"Unhid last {count} object(s)")
                return count

        # Fallback to SketchUpExtras._hide_history if populated externally
        legacy = getattr(self, "_hide_history", None)
        while legacy:
            bids, mids = legacy.pop()
            rest_b = [int(i) for i in bids if int(i) in hidden_b]
            rest_m = [int(i) for i in mids if int(i) in hidden_m]
            if rest_b or rest_m:
                hidden_b.difference_update(rest_b)
                hidden_m.difference_update(rest_m)
                count = len(rest_b) + len(rest_m)
                self._supro_after_visibility_change(f"Unhid last {count} object(s)")
                return count

        if hasattr(self, "statusBar"):
            self.statusBar().showMessage("Nothing hidden to unhide")
        return 0

    def su_unhide_selected(self) -> int:
        """Unhide any hidden objects currently selected in the scene or in the Outliner."""
        self._supro_ensure_state()
        cand_b: set[int] = set()
        cand_m: set[int] = set()
        if hasattr(self, "_selection"):
            sb, sm = self._selection()
            cand_b.update(sb)
            cand_m.update(sm)

        tree = getattr(self, "outliner_tree", None)
        if tree is not None:
            prj = getattr(self, "project", None)
            for it in tree.selectedItems():
                data = it.data(0, Qt.UserRole)
                if not isinstance(data, tuple) or len(data) != 2:
                    continue
                kind, key = data
                if kind in ("group", "component") and prj is not None and hasattr(prj, "group_items"):
                    gb, gm = prj.group_items(key)
                    cand_b.update(gb)
                    cand_m.update(gm)
                elif kind == "building":
                    cand_b.add(key)
                elif kind == "model":
                    cand_m.add(key)

        return self._supro_unhide_ids(sorted(cand_b), sorted(cand_m))

    def su_unhide_all(self) -> int:
        """Restore ALL hidden buildings, roofs and 3D models and clear the hide stack."""
        self._supro_ensure_state()
        hidden_b = self._supro_hidden_b()
        hidden_m = self._supro_hidden_m()
        hidden_r = self._supro_hidden_r()
        count = len(hidden_b) + len(hidden_m) + len(hidden_r)
        hidden_b.clear()
        hidden_m.clear()
        hidden_r.clear()
        self._su_hidden_stack.clear()
        legacy = getattr(self, "_hide_history", None)
        if isinstance(legacy, list):
            legacy.clear()
        self._supro_after_visibility_change(
            f"Unhid all {count} object(s)" if count else "Nothing was hidden"
        )
        return count

    def show_hidden_objects(self) -> bool:
        """Whether View -> Hidden Objects ghosted preview mode is enabled."""
        return bool(getattr(self, "_show_hidden_objects", False))

    def set_show_hidden_objects(self, on: bool) -> bool:
        """Toggle View -> Hidden Objects translucent ghost preview for hidden buildings & models."""
        self._supro_ensure_state()
        on = bool(on)
        self._show_hidden_objects = on

        act = getattr(self, "show_hidden_act", None)
        if act is not None and act.isCheckable() and act.isChecked() != on:
            act.blockSignals(True)
            act.setChecked(on)
            act.blockSignals(False)

        if on:
            self._supro_render_hidden_ghosts()
            msg = "View Hidden Objects: ON (hidden objects shown as translucent ghosts)"
        else:
            self._supro_clear_hidden_ghosts()
            msg = "View Hidden Objects: OFF"

        if hasattr(self, "statusBar"):
            self.statusBar().showMessage(msg)
        if getattr(self, "plotter", None) is not None:
            self.plotter.render()
        return on

    def _supro_clear_hidden_ghosts(self):
        plotter = getattr(self, "plotter", None)
        names = list(getattr(self, "_supro_ghost_actors", ()))
        self._supro_ghost_actors = []
        if plotter is None:
            return
        for name in names:
            try:
                plotter.remove_actor(name, render=False)
            except Exception:
                pass

    def _supro_render_hidden_ghosts(self):
        """Render hidden buildings and models as non-pickable translucent wireframe/mesh ghosts."""
        self._supro_clear_hidden_ghosts()
        if not self.show_hidden_objects():
            return
        plotter = getattr(self, "plotter", None)
        prj = getattr(self, "project", None)
        if plotter is None or prj is None:
            return

        all_b = {b.id for b in getattr(prj, "buildings", ())}
        all_m = {m.id for m in getattr(prj, "models", ())}
        hid_b = self._supro_hidden_b() & all_b
        hid_m = self._supro_hidden_m() & all_m
        if not hid_b and not hid_m:
            return

        try:
            objs = prj.model_objects(
                hidden=(all_b - hid_b),
                plain=True,
                hidden_models=(all_m - hid_m),
                scan=False,
            )
        except Exception:
            objs = []

        for i, o in enumerate(objs):
            verts = getattr(o, "vertices", None)
            faces = getattr(o, "faces", None)
            if verts is None or faces is None or len(verts) == 0 or len(faces) == 0:
                continue
            mesh = pv.PolyData.from_regular_faces(np.asarray(verts, float), np.asarray(faces, np.int64))
            name = f"supro_hidden_ghost_{i}"
            actor = plotter.add_mesh(
                mesh,
                color=_GHOST_COLOR,
                opacity=_GHOST_OPACITY,
                show_edges=True,
                edge_color=_GHOST_EDGE_COLOR,
                line_width=1.0,
                name=name,
                reset_camera=False,
                pickable=False,
                ambient=0.45,
                diffuse=0.55,
                render=False,
            )
            if actor is not None and hasattr(actor, "UseBoundsOff"):
                actor.UseBoundsOff()
            self._supro_ghost_actors.append(name)
